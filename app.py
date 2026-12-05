#!/usr/bin/env python3
"""Integrated, dependency-free Voice Companion prototype for local review."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from pathlib import Path
import json, re, time, os, base64, threading, urllib.request, urllib.error

HOST, PORT = "127.0.0.1", 8000
ROOT = Path(__file__).resolve().parent

# Load a simple local .env file without requiring python-dotenv.
def load_local_env():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value

load_local_env()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Size limits (the old 2 MB request / 512 KB audio caps were what triggered "request is too large").
MAX_BODY_BYTES = 25 * 1024 * 1024   # whole JSON request
MAX_AUDIO_BYTES = 12 * 1024 * 1024  # decoded audio sent inline to Gemini

try:
    from vc import ml as VCML, intervention as VCINT, gemini as VCGEM, responder as VCRESP, phone as VCPHONE, speech_model as VCSPEECH, phone_audio as VCPA
except Exception as _e:  # keep the app runnable without the ML layer
    VCML = VCINT = VCGEM = VCRESP = VCPHONE = VCSPEECH = VCPA = None
    print("[warn] ML layer unavailable:", _e)

MEMORIES, HISTORY = [], []
MEM_FILE = ROOT / "data" / "memory_store.json"
PERSIST = os.environ.get("VC_PERSIST_MEMORY", "").strip() == "1"   # opt-in: saves what you say to data/memory_store.json
def _save_memory():
    if not PERSIST: return
    try: MEM_FILE.write_text(json.dumps({"memories": MEMORIES, "history": HISTORY}, ensure_ascii=False), encoding="utf-8")
    except OSError as e: print("[warn] could not save memory:", e)
if PERSIST and MEM_FILE.exists():
    try:
        _d = json.loads(MEM_FILE.read_text(encoding="utf-8")); MEMORIES[:] = _d.get("memories", []); HISTORY[:] = _d.get("history", [])
    except (OSError, ValueError): pass
EMOTIONS = {
 "stressed":["stressed","overwhelmed","deadline","anxious","pressure","worried","panic","nervous"],
 "frustrated":["annoyed","frustrated","angry","sick of","fed up","furious"],
 "sad":["sad","down","upset","lonely","hurt","crying","hopeless","disappointed"],
 "happy":["happy","excited","great","awesome","thrilled","glad","proud","wonderful"]}
SPEECH_MAP={"calm":"neutral","agitated":"stressed","upbeat":"happy","flat":"sad"}
SPEECH_CONF={"calm":.48,"agitated":.88,"upbeat":.72,"flat":.62}
RULES=[
("logical_leap",r"\b(so|therefore|thus|hence|which means|that means|that proves|this proves)\b","The conclusion may go further than the reason supports.","What else would need to be true for that conclusion to hold?"),
("unsupported_claim",r"\b(obviously|definitely|guaranteed|everyone knows|trust me|no doubt|for sure)\b","The statement sounds confident, but the supporting evidence is not clear yet.","What fact or example supports this belief?"),
("missing_context",r"\b(haven't checked|didn't check|don't know|no idea|no clue|without knowing|not sure what|haven't asked)\b","Some information that could change the decision may still be missing.","What is the most important thing to find out before deciding?"),
("contradiction",r"\b(but|however|although|even though|anyway)\b","Two parts of the message may be pulling in different directions.","Which priority matters more to you right now?"),
("overgeneralization",r"\b(always|never|everyone|nobody|no one|nothing ever|every time)\b","A broad word may be turning a few experiences into a general rule.","Can you think of an example where it was different?"),
("ignored_risk",r"\b(what could go wrong|no backup|don't need a backup|all my savings|no plan b|not worried about the risk|won't matter)\b","The downside or an alternative plan may need more attention.","If this does not work out, what is your backup plan?"),
("emotional_reasoning",r"\b(i feel like|i feel that|it feels like|because i feel|feels as if)\b","A strong feeling may be influencing how certain the conclusion seems.","Apart from how it feels, what facts point in the same direction?"),
("all_or_nothing",r"\b(all or nothing|complete failure|total failure|nothing matters|ruined everything)\b","The options may be framed as extremes when there could be a middle path.","What would a realistic middle option look like?")]
ORDER=[x[0] for x in RULES]
STOP=set("a an the and or but so if then this that it is are was were be been being i me my mine you your yours we our they them he she to of in on at for with from by as about into than too very have has had do does did not no yes can could would should will just like really what when where why how who which am".split())

def words(text): return set(w for w in re.findall(r"[a-z']+",text.lower()) if len(w)>2 and w not in STOP)
def rule_emotion(text):
 low=text.lower()
 for label,keys in EMOTIONS.items():
  hits=[k for k in keys if k in low]
  if hits:return {"label":label,"confidence":round(min(.95,.55+.12*len(hits)),2),"evidence":hits[:4]}
 pos=sum(low.count(k) for k in ["love","thankful","won","success","enjoy"])
 neg=sum(low.count(k) for k in ["bad","fail","hate","difficult","terrible"])
 return {"label":"happy" if pos>neg else "sad" if neg>pos else "neutral","confidence":.58 if pos>neg else .54 if neg>pos else .45,"evidence":[]}
def leap(text):
 m=re.search(r"\b(so|therefore|thus|hence|which means|that means|that proves|this proves)\b",text,re.I)
 if not m:return None
 p,c=text[:m.start()].strip(" ,;.-"),text[m.end():].strip(" ,;.-")
 if len(p.split())<3 or len(c.split())<2:return None
 weak=bool(re.search(r"\b(one time|once|my friend|someone said|today|a few|one case|this week)\b",p,re.I))
 sure=bool(re.search(r"\b(definitely|obviously|clearly|guaranteed|must|proves?)\b",c,re.I))
 hedge=bool(re.search(r"\b(maybe|might|could|not sure|only one case|not assuming|compare)\b",text,re.I))
 return {"premise":p,"conclusion":c,"score":round(max(0,min(1,.4+.3*weak+.3*sure-.4*hedge)),2)}
def rule_blindspots(text):
 out=[]
 for label,pat,why,q in RULES:
  hits=re.findall(pat,text,re.I)
  if hits:
   f={"label":label,"confidence":round(min(.94,.58+.09*len(hits)),2),"evidence":text,"explanation":why,"question":q}
   if label=="logical_leap":
    l=leap(text)
    if not l or l["score"]<.5:continue   # "so" alone (e.g. "so happy") is not a leap
    f.update({"premise":l["premise"],"conclusion":l["conclusion"],"confidence":max(f["confidence"],l["score"])})
   out.append(f)
 out.sort(key=lambda f:ORDER.index(f["label"]))
 return out[:4]
def emotion(text):
 """Trained TF-IDF/LogReg emotion model; keyword rules only if the model is unavailable.
 Rule keyword hits override a low-confidence 'neutral' so explicit emotion words are never lost."""
 r=rule_emotion(text);m=VCML.predict_emotion(text) if VCML else None
 if not m:r["source"]="keyword_rules";return r
 if m["label"]=="neutral" and r["evidence"]:m=dict(m,label=r["label"],confidence=max(m["confidence"],r["confidence"]),evidence=r["evidence"])
 else:m["evidence"]=r["evidence"]
 return m
def blindspots(text):
 """Union of trained multi-label classifier (prob>=0.42) and the explainable rule layer."""
 rules={f["label"]:f for f in rule_blindspots(text)};ml=VCML.predict_blindspots(text) if VCML else None
 if not ml:
  for f in rules.values():f["source"]="rules"
  return list(rules.values())
 hits,_all=ml;out={}
 for label,p in hits:
  q=dict(zip(ORDER,[x[3] for x in RULES]))[label];why=dict(zip(ORDER,[x[2] for x in RULES]))[label]
  out[label]={"label":label,"confidence":round(float(p),2),"evidence":text,"explanation":why,"question":q,"source":"trained_classifier"}
 for label,f in rules.items():
  if label in out:out[label]["confidence"]=round(max(out[label]["confidence"],f["confidence"]),2);out[label]["source"]="classifier+rules"
  else:f["source"]="rules";out[label]=f
  if label=="logical_leap" and "premise" in f:out[label].update({"premise":f["premise"],"conclusion":f["conclusion"]})
 res=sorted(out.values(),key=lambda f:-f["confidence"])[:4]
 return res
MEM_GENERIC=set("know think feel feeling felt like right good going want need get got make thing things something anything still much more little well okay maybe today now".split())
def _stem(w): return w[:-3]+"y" if w.endswith("ies") and len(w)>5 else w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w)>3 else w
def mem_words(text): return set(_stem(w) for w in words(text) if "'" not in w and w not in MEM_GENERIC)   # plural-insensitive; drops contractions and generic verbs
def memories_for(text,pool=None):
 """Earlier turns that share at least 2 topical (non-generic) words with the new message."""
 q=mem_words(text);rank=[]
 for m in (MEMORIES if pool is None else pool):
  w=mem_words(m["text"]);shared=len(q&w);score=shared/max(1,len(q|w))
  if shared>=2 and score>=.15:rank.append((score,m))
 rank.sort(key=lambda x:x[0],reverse=True)
 return [{"text":m["text"],"tag":m["tag"],"relevance":round(s,2)} for s,m in rank[:2]]
def intent(text):
 t=text.lower()
 if any(k in t for k in ["should i","what should","advice","what do you think","how do i"]):return "ask_advice"
 if any(k in t for k in ["stressed","overwhelmed","frustrated","upset","tired","worried"]):return "vent"
 if any(k in t for k in ["got the","passed","excited","won","offer"]):return "share_good_news"
 if any(k in t for k in ["remember","last time","earlier","again"]):return "reflect"
 return "open_conversation"
def response(fused,findings,mems):
 note=(" I’m connecting this with something you mentioned earlier: "+mems[0]["text"].rstrip(".")+".") if mems and mems[0]["relevance"]>=.12 else ""
 if findings:
  opener={"stressed":"That sounds like a lot to manage right now.","sad":"I’m sorry this is weighing on you.","frustrated":"I can hear how frustrating this feels.","happy":"It’s good that you’re thinking this through.","neutral":"Thanks for talking this through with me."}.get(fused,"Thanks for talking this through with me.")
  return opener+note+" "+" ".join(f["explanation"]+" "+f["question"] for f in findings[:2])
 return {"stressed":"That sounds like a lot to carry right now."+note+" Let’s break it into one manageable next step. What feels most urgent?","sad":"I’m sorry it feels difficult right now."+note+" We can take this one step at a time. What would feel helpful in this moment?","frustrated":"That sounds frustrating."+note+" Let’s separate what you can control from what you can’t. What happened first?","happy":"That’s lovely to hear!"+note+" What part of this feels most exciting to you?","neutral":"I’m listening."+note+" Would you like to explore the situation, compare options, or just talk it through?"}.get(fused,"I’m listening. What would feel most helpful to explore?")
OPENERS={"stressed":"That sounds like a lot to manage right now.","sad":"I'm sorry this is weighing on you.","frustrated":"I can hear how frustrating this feels.","happy":"It's good to hear that.","neutral":"Thanks for sharing that."}
def local_reply(fused,decision,findings,mems):
 note=(" This connects with something you mentioned earlier: "+mems[0]["text"].rstrip(".")+".") if mems and mems[0]["relevance"]>=.12 else ""
 op=OPENERS.get(fused,OPENERS["neutral"])+note
 if decision["type"]=="none" or not findings:return op+" What would feel most helpful to talk through?"
 f=next((x for x in findings if x["label"]==decision["category"]),findings[0])
 if decision["type"]=="alternative_perspective":return op+" "+f["explanation"]+" "+f["question"]
 return op+" "+f["question"]
def classify_voice(features):
 """Estimate vocal delivery from acoustic prosody measured in the browser.
 This is a transparent heuristic, not a trained emotion-recognition model.
 """
 if not isinstance(features, dict):
  return {"label":"neutral","confidence":0.35,"delivery":"No voice recording analyzed","features":{},"note":"Text-only analysis; record your voice for acoustic analysis."}
 try:
  pitch=float(features.get("pitch_median_hz",0) or 0)
  pitch_var=float(features.get("pitch_variation_hz",0) or 0)
  rms=float(features.get("rms",0) or 0)
  rate=float(features.get("speaking_rate_wpm",0) or 0)
  duration=float(features.get("duration_seconds",0) or 0)
 except (TypeError,ValueError):
  return {"label":"neutral","confidence":0.35,"delivery":"Voice features unavailable","features":{},"note":"Could not interpret acoustic features."}
 if duration < 0.5 or rms <= 0:
  label,delivery,confidence="neutral","Too little usable audio",0.35
 elif rms > 0.075 and (pitch_var > 32 or rate > 155):
  label,delivery,confidence="stressed","High-energy voice with elevated pitch variation or fast pace",0.67
 elif rms > 0.075 and pitch_var <= 32:
  label,delivery,confidence="frustrated","Loud, relatively steady vocal delivery",0.58
 elif rms > 0.045 and pitch > 175 and pitch_var > 25:
  label,delivery,confidence="happy","Energetic delivery with higher pitch and variation",0.58
 elif rms < 0.025 and (pitch_var < 24 or pitch <= 0):
  label,delivery,confidence="sad","Soft, low-energy vocal delivery",0.55
 elif rate > 175 and pitch_var > 28:
  label,delivery,confidence="stressed","Fast speech with variable pitch",0.58
 else:
  label,delivery,confidence="neutral","Moderate-energy, relatively steady delivery",0.52
 safe={"pitch_median_hz":round(pitch,1),"pitch_variation_hz":round(pitch_var,1),"rms":round(rms,4),"speaking_rate_wpm":round(rate,1),"duration_seconds":round(duration,2)}
 return {"label":label,"confidence":confidence,"delivery":delivery,"features":safe,"note":"Estimated from recorded audio energy, pitch variation and speech pace. Heuristic estimate, not a clinically validated or trained emotion model."}

def process(text,mood="calm",remember=True,voice_features=None,voice_model=None,suppress_blind=False):
 text=(text or "").strip()
 if not text:raise ValueError("Please enter a message.")
 te=emotion(text)
 if isinstance(voice_model,dict) and voice_model.get("label") in ("stressed","sad","frustrated","happy","neutral"):
  se=voice_model["label"];sc=float(voice_model.get("confidence",.5))
  se_info={"label":se,"confidence":round(sc,2),"delivery":"Trained speech-emotion model (RAVDESS)","features":(voice_features if isinstance(voice_features,dict) else {}),"note":"Trained on acted studio speech; real-world accuracy is lower. Estimate, not a diagnosis."}
 elif voice_features is not None:
  se_info=classify_voice(voice_features); se=se_info["label"]; sc=se_info["confidence"]
 elif mood in SPEECH_MAP:
  se=SPEECH_MAP[mood];sc=SPEECH_CONF[mood]
  se_info={"label":se,"confidence":sc,"delivery":"Legacy simulated tone input","features":{},"note":"Simulated tone input; use microphone recording for acoustic analysis."}
 else:
  se="neutral";sc=.35
  se_info={"label":se,"confidence":sc,"delivery":"Text-only fallback","features":{},"note":"No recorded audio was provided."}
 tw=max(.35,te["confidence"])
 fused=te["label"] if te["label"]==se else se if (te["label"]=="neutral" and se in ("stressed","sad","frustrated")) or sc>tw+.12 else te["label"]
 total=tw+sc;mems=memories_for(text);findings=[] if suppress_blind else blindspots(text)
 gem={"used":False,"error":None,"review":None,"selection":None}
 reply_emo=fused
 if VCGEM and VCGEM.enabled():                      # Gemini judges BOTH wording and voice, then picks dataset rows
  rev,err=VCGEM.review({"transcript":text,"text_emotion":{"label":te["label"],"confidence":te["confidence"]},
   "voice":{"heuristic_label":se,"confidence":sc,"delivery":se_info.get("delivery"),"measurements":se_info.get("features") or {}},
   "fused_emotion_rule":fused,"detected_blind_spots":[{"label":f["label"],"confidence":f["confidence"]} for f in findings],
   "earlier_turns":[m["text"] for m in mems],"small_talk_only":bool(suppress_blind)})
  if rev:
   gem.update(used=True,review=rev)
   if rev["emotion"]:reply_emo=rev["emotion"]
   if not suppress_blind:
    keep=[f for f in findings if f["label"] in rev["keep"]]
    rl={x[0]:x for x in RULES}
    for a in rev["add"]:
     x=rl[a["label"]];keep.append({"label":a["label"],"confidence":round(a["confidence"],2),"evidence":text,"explanation":x[2],"question":x[3],"source":"gemini"})
    findings=sorted(keep,key=lambda f:-f["confidence"])[:4]
  else:gem["error"]=err   # suppress_blind: small talk (e.g. 'how is your day?') should not be challenged
 decision=VCINT.decide(findings,reply_emo) if VCINT else {"type":"reflective_question","category":findings[0]["label"] if findings else "none","confidence":0,"softened_for_emotion":False,"reason":"policy module unavailable"}
 reflection=VCINT.reflection_status(HISTORY[-1] if HISTORY else None,text) if VCINT else None
 chooser=None
 if VCGEM and VCGEM.enabled():
  def chooser(pools):
   ctx={"transcript":text,"emotion":reply_emo,"voice_delivery":se_info.get("delivery"),"voice_measurements":se_info.get("features") or {},
        "blind_spot":decision.get("category"),"intervention":decision.get("type"),"earlier_turn":mems[0]["text"] if mems else None}
   r,err=VCGEM.choose(ctx,pools)
   return r if r is not None else {"error":err}
 gen=VCRESP.generate(text,reply_emo,findings,decision,mems,chooser=chooser) if VCRESP else None
 if gen:
  gem["selection"]=gen.get("selection")
  if gem["selection"] and gem["selection"].get("error") and not gem["error"]:gem["error"]=gem["selection"]["error"]
  gem["used"]=gem["used"] or gem["selection"]["by"]=="gemini"
 reply=gen["reply"] if gen else local_reply(fused,decision,findings,mems)
 result={"transcript":text,"text_emotion":te,"speech_emotion":se_info,"fused_emotion":{"label":fused,"confidence":round(max(tw/total,sc/total),2),"modality_weights":{"text":round(tw/total,2),"speech":round(sc/total,2)}},"blind_spots":[f["label"] for f in findings],"findings":findings,"retrieved_memories":mems,"intent":intent(text),"response_tone":{"stressed":"calm and reassuring","sad":"gentle and supportive","frustrated":"steady and validating","happy":"warm and enthusiastic","neutral":"friendly and even"}.get(fused,"friendly and even"),"companion_reply":reply,"gemini_decision":gem,"reply_emotion":reply_emo,"reply_source":(gen["source"] if gen else "builtin_fallback_templates"),"reply_parts":(gen["parts"] if gen else []),"follow_up_question":(gen["follow_up_question"] if gen else None),"intervention":decision,"reflection":reflection,"voice_output":{"status":"tts_ready","text_to_speak":reply},"prototype_notes":["Emotion and blind-spot detection use models trained on data/*.csv plus the explainable rule layer; the intervention policy gates what the companion says.","Every word of the reply is retrieved from data/response_corpus.csv by the response engine. Gemini does not write or alter the reply: it only transcribes speech to text and reads the finished reply aloud.","Vocal delivery is estimated from acoustic pitch, energy and pace (heuristic, not a trained model).","Memory lasts until reset or server shutdown."]}
 if remember:MEMORIES.append({"text":text,"tag":"conversation_context","timestamp":time.time()});HISTORY.append({"text":text,"emotion":fused,"blind_spots":result["blind_spots"],"category":decision["category"],"question":(next((f["question"] for f in findings if f["label"]==decision["category"]),None) if decision["type"]!="none" else None)})
 _save_memory()
 return result


_SESSION_LOCK=threading.Lock()
def phone_reply(sess,text,voice=None):
 """Run one phone turn through the same pipeline, with the caller's own memory/history (no cross-call leakage). Returns the full result dict.
 voice (record mode) = {"voice_features":..., "voice_model":...}. The first answer ('how is your day?') is small talk: no blind-spot challenge."""
 global MEMORIES,HISTORY
 v=voice or {}
 with _SESSION_LOCK:
  saved=(MEMORIES,HISTORY);MEMORIES,HISTORY=sess["memories"],sess["history"]
  try:return process(text,None,True,v.get("voice_features"),v.get("voice_model"),suppress_blind=(sess["turns"]==1))
  finally:MEMORIES,HISTORY=saved

def phone_record(params,c):
 """Record mode: download the caller's audio from Twilio, transcribe it with Gemini, measure the voice. -> (text, voice dict | None)"""
 if not (VCPA and VCGEM):return "",None
 raw=VCPA.fetch_recording(params.get("RecordingUrl",""),params.get("AccountSid",""),c["token"])
 if not raw:print("[warn] could not download the Twilio recording (record mode needs TWILIO_AUTH_TOKEN)");return "",None
 try:y,sr=VCPA.decode_wav(raw)
 except ValueError as e:print("[warn] unreadable recording:",e);return "",None
 wav=VCPA.to_pcm16_wav(y,sr)
 txt,err=VCGEM.transcribe(base64.b64encode(wav).decode("ascii"),"audio/wav")
 if txt is None:print("[warn] Gemini transcription failed:",err);txt=""
 voice={"voice_features":VCPA.prosody(y,sr,txt),"voice_model":(VCSPEECH.predict_wav(wav) if VCSPEECH else None)}
 threading.Thread(target=VCPA.delete_recording,args=(params.get("RecordingUrl",""),params.get("AccountSid",""),c["token"]),daemon=True).start()
 return txt,voice

class Handler(BaseHTTPRequestHandler):
 def send(self,code,body,ctype="application/json; charset=utf-8"):
  b=body.encode("utf-8") if isinstance(body,str) else body
  self.send_response(code);self.send_header("Content-Type",ctype);self.send_header("Content-Length",str(len(b)));self.send_header("Cache-Control","no-store");self.send_header("Access-Control-Allow-Origin","*");self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS");self.send_header("Access-Control-Allow-Headers","Content-Type");self.end_headers();self.wfile.write(b)
 def do_OPTIONS(self):
  self.send_response(204);self.send_header("Access-Control-Allow-Origin","*");self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS");self.send_header("Access-Control-Allow-Headers","Content-Type");self.send_header("Content-Length","0");self.end_headers()
 def do_GET(self):
  p=urlparse(self.path).path
  if p=="/":self.send(200,(ROOT/"index.html").read_text(encoding="utf-8"),"text/html; charset=utf-8")
  elif p=="/api/status":
   self.send(200,json.dumps({"models":VCML.status() if VCML else {"loaded":False},"gemini_configured":bool(os.environ.get("GEMINI_API_KEY","").strip()),"gemini_model":GEMINI_MODEL,"stt":"Gemini transcription only (server) + browser SpeechRecognition (live)","reply_engine":"data/response_corpus.csv retrieval (no LLM)","speech_emotion_model":(VCSPEECH.metrics() or "trained model present") if (VCSPEECH and VCSPEECH.available()) else "not trained: heuristic in use (run scripts/train_speech_emotion.py)","phone":{"webhook":"POST /voice/incoming","mode":os.environ.get("PHONE_MODE","gather"),"call_log":"GET /api/calls","signature_check":bool(os.environ.get("TWILIO_AUTH_TOKEN","").strip()),"public_base_url":os.environ.get("PUBLIC_BASE_URL","")},"datasets":{"blindspot_train.csv":"data/blindspot_train.csv","emotion_train.csv":"data/emotion_train.csv","response_corpus.csv":"data/response_corpus.csv"}}))
  elif p=="/api/calls":self.send(200,json.dumps({"calls":(VCPHONE.CALL_LOG if VCPHONE else [])},ensure_ascii=False))   # per-turn transcript + emotion of recent calls (memory only)
  elif p=="/health":self.send(200,json.dumps({"status":"ok","service":"voice-companion-prototype"}))
  else:self.send(404,json.dumps({"error":"Not found"}))
 def voice(self,p,raw):
  """Twilio webhooks (form-encoded). Returns TwiML (text/xml)."""
  from urllib.parse import parse_qs
  if not VCPHONE:self.send(503,"<Response/>","text/xml");return
  params={k:v[0] for k,v in parse_qs(raw.decode("utf-8","replace"),keep_blank_values=True).items()};c=VCPHONE.cfg()
  if c["token"]:   # validate that the request really comes from Twilio
   url=(c["base_url"] or "http://%s"%self.headers.get("Host",""))+self.path
   if not VCPHONE.valid_signature(url,params,self.headers.get("X-Twilio-Signature",""),c["token"]):self.send(403,"<Response/>","text/xml");return
  if p=="/voice/incoming":self.send(200,VCPHONE.incoming(params),"text/xml; charset=utf-8")
  elif p=="/voice/turn":
   if c["mode"]=="record" and params.get("RecordingUrl") and params.get("CallStatus") not in ("completed","canceled","failed"):
    txt,vc=phone_record(params,c);self.send(200,VCPHONE.turn(params,phone_reply,text=txt,voice=vc),"text/xml; charset=utf-8")
   else:self.send(200,VCPHONE.turn(params,phone_reply),"text/xml; charset=utf-8")
  else:self.send(404,"<Response/>","text/xml")
 def do_POST(self):
  global MEMORIES,HISTORY
  p=urlparse(self.path).path;length=int(self.headers.get("Content-Length","0"))
  if length>MAX_BODY_BYTES:
   remaining=length
   while remaining>0:
    chunk=self.rfile.read(min(65536,remaining))
    if not chunk:break
    remaining-=len(chunk)
   self.send(413,json.dumps({"error":"Request body is too large (%d MB, max %d MB). Please record a shorter clip."%(length//(1024*1024),MAX_BODY_BYTES//(1024*1024))}));return
  raw=self.rfile.read(length)
  if p.startswith("/voice/"):return self.voice(p,raw)
  try:data=json.loads(raw.decode("utf-8") or "{}")
  except (json.JSONDecodeError,UnicodeDecodeError):self.send(400,json.dumps({"error":"Invalid JSON request"}));return
  if p=="/api/tts":
   audio,err=VCGEM.tts(str(data.get("text",""))[:900],str(data.get("voice","Kore"))) if VCGEM else (None,"TTS module unavailable")
   self.send(200 if audio else 502,json.dumps({"audio_wav_base64":audio} if audio else {"error":err}));return
  if p=="/api/reset":MEMORIES,HISTORY=[],[];_save_memory();self.send(200,json.dumps({"status":"reset"}))
  elif p=="/api/transcribe":
   audio=data.get("audio_data")
   if not audio:self.send(400,json.dumps({"error":"No audio supplied."}));return
   try:
    wav=base64.b64decode(audio,validate=True)
    if len(wav)>MAX_AUDIO_BYTES:self.send(413,json.dumps({"error":"Audio too large; record a shorter clip."}));return
   except Exception:self.send(400,json.dumps({"error":"Invalid audio payload."}));return
   vm=VCSPEECH.predict_wav(wav) if VCSPEECH else None          # trained speech-emotion model (if trained); independent of Gemini
   txt,err=VCGEM.transcribe(audio,str(data.get("audio_mime","audio/wav"))) if VCGEM else (None,"Gemini module unavailable")
   out={"transcript":txt,"engine":"gemini-stt","voice_model":vm}
   if txt is None:out["error"]=err
   self.send(200 if (txt is not None or vm) else 502,json.dumps(out))
  elif p=="/api/analyze":
   try:
    text=str(data.get("text","") or "").strip()
    if not text:raise ValueError("Please speak or type something first (voice is transcribed to text before analysis).")
    result=process(text,data.get("mood"),bool(data.get("remember",True)),data.get("voice_features"),data.get("voice_model"))
    self.send(200,json.dumps(result,ensure_ascii=False))
   except ValueError as e:self.send(400,json.dumps({"error":str(e)}))
   except Exception as e:
    import traceback;traceback.print_exc()
    self.send(500,json.dumps({"error":"Server error while analyzing: %s: %s."%(type(e).__name__,e)}))
  else:self.send(404,json.dumps({"error":"Not found"}))
 def log_message(self,fmt,*args):print("[http] %s - %s"%(self.address_string(),fmt%args))
if __name__=="__main__":
 print("Voice Companion integrated prototype. Open http://127.0.0.1:%d"%PORT)
 print("Gemini transcribes, speaks, judges emotion/blind spots from text + voice, and selects which dataset rows to reply with (it never writes text): configure GEMINI_API_KEY in .env. Press Ctrl+C to stop.")
 if VCML:
  threading.Thread(target=VCML.load,daemon=True).start()
 if os.environ.get("PHONE_MODE","").strip().lower()=="record" and not (os.environ.get("TWILIO_AUTH_TOKEN","").strip() and os.environ.get("GEMINI_API_KEY","").strip()):
  print("[warn] PHONE_MODE=record needs both TWILIO_AUTH_TOKEN and GEMINI_API_KEY in .env, otherwise calls cannot be transcribed.")
 try:ThreadingHTTPServer((HOST,PORT),Handler).serve_forever()
 except KeyboardInterrupt:print("\nServer stopped.")

import json, subprocess, sys, time, unittest, urllib.request, urllib.error, os, threading, base64, hmac, hashlib
from unittest.mock import patch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import app

class PipelineTests(unittest.TestCase):
    def setUp(self):
        app.MEMORIES.clear(); app.HISTORY.clear()
    def test_emotion_and_fusion(self):
        out=app.process("I am overwhelmed by this deadline and feel nervous","agitated",False)
        self.assertEqual(out["text_emotion"]["label"],"stressed")
        self.assertEqual(out["speech_emotion"]["label"],"stressed")
        self.assertEqual(out["fused_emotion"]["label"],"stressed")
        self.assertAlmostEqual(sum(out["fused_emotion"]["modality_weights"].values()),1.0,places=2)
    def test_logical_leap_and_unsupported_claim(self):
        out=app.process("My friend did it once, so it will definitely work for me.","calm",False)
        self.assertIn("logical_leap",out["blind_spots"])
        self.assertIn("unsupported_claim",out["blind_spots"])
        self.assertTrue(out["findings"][0]["question"])
    def test_contradiction(self):
        out=app.process("I need to save money, but I will buy the expensive laptop anyway.","calm",False)
        self.assertIn("contradiction",out["blind_spots"])
    def test_memory_retrieval(self):
        app.process("I am worried about my project deadline tomorrow.","calm",True)
        out=app.process("I am still worried about the project deadline.","calm",False)
        self.assertTrue(out["retrieved_memories"])
    def test_memory_is_second_person_and_topical(self):
        app.MEMORIES.clear(); app.HISTORY.clear()
        app.process("I don't know how to share this but I didn't feel like I am very good right now.","calm",True)
        out=app.process("I'm stressed about the interview, I need to share my work but I don't know the team.","calm",False)
        self.assertEqual(out["retrieved_memories"],[])          # only generic overlap -> no memory
        app.process("I'm worried my project deadline is tomorrow.","calm",True)
        out=app.process("I still feel the project deadline is impossible.","calm",False)
        mem=[p["text"] for p in out["reply_parts"] if p["kind"]=="memory"]
        self.assertTrue(mem); self.assertNotIn(" I'm ",mem[0]); self.assertIn("you're worried",mem[0])
    def test_recorded_voice_features_are_used(self):
        features={"pitch_median_hz":205,"pitch_variation_hz":48,"rms":0.09,"speaking_rate_wpm":170,"duration_seconds":5}
        out=app.process("I am talking about my project",None,False,features)
        self.assertEqual(out["speech_emotion"]["label"],"stressed")
        self.assertIn("pitch_median_hz",out["speech_emotion"]["features"])
        self.assertIn("not a clinically validated",out["speech_emotion"]["note"])
    def test_voice_feature_fallback(self):
        out=app.process("I want to talk",None,False,None)
        self.assertEqual(out["speech_emotion"]["label"],"neutral")
        self.assertIn("Text-only",out["speech_emotion"]["delivery"])
    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError): app.process("   ")
    def test_review_ui_and_routes_are_present(self):
        html=(ROOT/"index.html").read_text(encoding="utf-8")
        self.assertIn("Voice Companion",html)
        self.assertIn("/api/analyze",html)
        self.assertIn("/api/reset",html)
        self.assertIn("Start voice recording",html)
        self.assertIn("extractVoiceFeatures",html)
        self.assertIn("rawPcmChunks",html)
        self.assertIn("createScriptProcessor",html)
        self.assertIn("classify_voice",(ROOT/"app.py").read_text())
        self.assertTrue(callable(app.Handler.do_GET))
        self.assertTrue(callable(app.Handler.do_POST))


    def test_gemini_only_judges_and_selects_never_writes_reply(self):
        import inspect
        from vc import gemini
        self.assertTrue(hasattr(gemini,"transcribe")); self.assertTrue(hasattr(gemini,"tts"))
        self.assertTrue(hasattr(gemini,"review")); self.assertTrue(hasattr(gemini,"choose"))
        self.assertFalse(hasattr(gemini,"write_reply")); self.assertFalse(hasattr(gemini,"reason"))
        self.assertIn("Output ONLY the transcript",gemini.TRANSCRIBE_PROMPT)
        self.assertIn("Never write advice or replies",gemini.REVIEW_PROMPT); self.assertIn("Never invent or edit text",gemini.CHOOSE_PROMPT)
        self.assertFalse(hasattr(app,"gemini_analyze_audio")); self.assertFalse(hasattr(app,"apply_gemini_result"))
    def _fake_gemini(self,review,pick):
        import json
        def fake(model,payload,timeout=40):
            sysm=payload["systemInstruction"]["parts"][0]["text"]
            if sysm.startswith("You are the judgement"): out=review
            else:
                slots=json.loads(payload["contents"][0]["parts"][0]["text"])["slots"]; out={k:pick(v) for k,v in slots.items()}
            return {"candidates":[{"content":{"parts":[{"text":json.dumps(out)}]}}]}
        return fake
    def test_gemini_review_drops_unsupported_blind_spot_and_picks_dataset_rows(self):
        import csv, os
        from vc import gemini
        feat={"pitch_median_hz":152.4,"pitch_variation_hz":48.1,"rms":0.1447,"speaking_rate_wpm":27.1,"duration_seconds":15}
        fake=self._fake_gemini({"emotion":"neutral","emotion_reason":"fragment","keep":[],"add":[{"label":"made_up","confidence":.9}],"note":""},lambda v:v[-1]["id"])
        with patch.dict(os.environ,{"GEMINI_API_KEY":"x"}), patch.object(gemini,"_post",fake):
            out=app.process("like to tell this to my parents.",None,False,feat)
        self.assertEqual(out["blind_spots"],[]); self.assertEqual(out["intervention"]["type"],"none")
        self.assertEqual(out["reply_emotion"],"neutral"); self.assertTrue(out["gemini_decision"]["used"])
        self.assertIn("missing_context",out["gemini_decision"]["review"]["dropped"]); self.assertEqual(out["gemini_decision"]["review"]["add"],[])
        corpus={r["text"] for r in csv.DictReader(open(ROOT/"data"/"response_corpus.csv",encoding="utf-8"))}
        for p in out["reply_parts"]: self.assertIn(p["text"],corpus)
        self.assertTrue(any(p["chosen_by"]=="gemini" for p in out["reply_parts"]))
    def test_gemini_failure_falls_back_to_local_models(self):
        import os
        from vc import gemini
        def boom(*a,**k): raise OSError("offline")
        with patch.dict(os.environ,{"GEMINI_API_KEY":"x"}), patch.object(gemini,"_post",boom):
            out=app.process("I always mess up presentations and nobody ever listens to me.","calm",False)
        self.assertIn("overgeneralization",out["blind_spots"]); self.assertEqual(out["reply_source"],"response_corpus.csv")
        self.assertTrue(out["gemini_decision"]["error"]); self.assertFalse(out["gemini_decision"]["used"])
    def test_gemini_cannot_pick_ids_outside_the_offered_rows(self):
        import os
        from vc import gemini
        fake=self._fake_gemini({"emotion":"stressed","emotion_reason":"","keep":["overgeneralization"],"add":[],"note":""},lambda v:10**6)
        with patch.dict(os.environ,{"GEMINI_API_KEY":"x"}), patch.object(gemini,"_post",fake):
            out=app.process("I always mess up presentations and nobody ever listens to me.","agitated",False)
        self.assertTrue(out["reply_parts"]); self.assertTrue(all(p["chosen_by"]=="local" for p in out["reply_parts"]))
    def test_transcribe_route_returns_transcript_from_gemini_stt(self):
        from http.server import ThreadingHTTPServer
        server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            with patch.object(app.VCGEM,"transcribe",return_value=("I am worried about my exams.",None)):
                req=urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/transcribe",data=json.dumps({"audio_data":"ZmFrZWF1ZGlv","audio_mime":"audio/wav"}).encode(),headers={"Content-Type":"application/json"},method="POST")
                body=json.loads(urllib.request.urlopen(req,timeout=3).read().decode())
            self.assertEqual(body["transcript"],"I am worried about my exams.")
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=2)

    def test_analyze_ignores_audio_and_replies_from_dataset(self):
        out=app.process("I always mess up presentations and nobody ever listens to me.",None,False)
        self.assertEqual(out["reply_source"],"response_corpus.csv")
        import csv
        corpus={r["text"] for r in csv.DictReader(open(ROOT/"data"/"response_corpus.csv",encoding="utf-8"))}
        for p in out["reply_parts"]:
            if p["kind"]!="memory": self.assertIn(p["text"],corpus)
        self.assertIn("overgeneralization",out["blind_spots"])

    def test_no_false_logical_leap_on_happy_news(self):
        out=app.process("I got the job offer today and I'm so happy!",None,False)
        self.assertNotIn("logical_leap",out["blind_spots"])

    def test_no_humor_when_sad(self):
        out=app.process("I feel like everything is my fault, I'm so sad and I always ruin things.",None,False)
        self.assertNotIn("humor",[p["kind"] for p in out["reply_parts"]])

    def test_browser_transcribes_then_analyzes_text(self):
        html=(ROOT/"index.html").read_text(encoding="utf-8")
        self.assertIn("/api/transcribe",html); self.assertIn("transcribeRecording",html)
        self.assertNotIn("audio_data,audio_mime,voice_features",html)

    def test_options_request_allows_direct_file_page_api_calls(self):
        from http.server import ThreadingHTTPServer
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/analyze", method="OPTIONS", headers={"Origin":"null", "Access-Control-Request-Method":"POST", "Access-Control-Request-Headers":"content-type"})
            with urllib.request.urlopen(req, timeout=3) as response:
                self.assertEqual(response.status, 204)
                self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), "*")
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=2)

    def test_frontend_has_local_server_diagnostic(self):
        html=(ROOT/"index.html").read_text(encoding="utf-8")
        self.assertIn("const API_BASE = (location.protocol === 'file:')", html)
        self.assertIn("Could not reach the local Voice Companion server", html)

if __name__=="__main__": unittest.main()


class MLLayerTests(unittest.TestCase):
    def setUp(self):
        app.MEMORIES.clear(); app.HISTORY.clear()
    def test_trained_models_load_and_predict(self):
        from vc import ml
        self.assertTrue(ml.load())
        self.assertEqual(ml.predict_emotion("I'm panicking, the exam is tomorrow and I'm not ready.")["label"], "stressed")
        hits, _ = ml.predict_blindspots("I'm putting all my savings into it, no plan B and I'm not worried about the risk.")
        self.assertIn("ignored_risk", [h[0] for h in hits])
    def test_intervention_gating_and_softening(self):
        from vc import intervention as I
        self.assertEqual(I.decide([], "neutral")["type"], "none")
        self.assertEqual(I.decide([{"label": "logical_leap", "confidence": .3}], "neutral")["type"], "none")
        self.assertEqual(I.decide([{"label": "logical_leap", "confidence": .6}], "neutral")["type"], "reflective_question")
        self.assertEqual(I.decide([{"label": "logical_leap", "confidence": .9}], "neutral")["type"], "alternative_perspective")
        d = I.decide([{"label": "logical_leap", "confidence": .9}], "sad")
        self.assertEqual(d["type"], "reflective_question"); self.assertTrue(d["softened_for_emotion"])
    def test_reflection_loop_between_turns(self):
        app.process("My friend tried it once, so it will definitely work for me.", None, True)
        out = app.process("Maybe you're right, it could be a one-off.", None, True)
        self.assertEqual(out["reflection"]["state"], "reconsidering")


class PhoneTests(unittest.TestCase):
    def setUp(self):
        from http.server import ThreadingHTTPServer
        from vc import phone
        phone.SESSIONS.clear(); app.MEMORIES.clear(); app.HISTORY.clear()
        self.server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True); self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}"
        self._tok=os.environ.pop("TWILIO_AUTH_TOKEN",None)
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=2)
        os.environ.pop("TWILIO_AUTH_TOKEN",None)
        if self._tok: os.environ["TWILIO_AUTH_TOKEN"]=self._tok
    def post(self,path,params,headers=None):
        from urllib.parse import urlencode
        req=urllib.request.Request(self.base+path,data=urlencode(params).encode(),headers=dict({"Content-Type":"application/x-www-form-urlencoded"},**(headers or {})),method="POST")
        try:
            r=urllib.request.urlopen(req,timeout=5); return r.status,r.read().decode(),r.headers.get("Content-Type")
        except urllib.error.HTTPError as e: return e.code,e.read().decode(),None
    def test_incoming_call_greets_and_listens(self):
        code,xml,ct=self.post("/voice/incoming",{"CallSid":"CA1"})
        self.assertEqual(code,200); self.assertIn("text/xml",ct)
        self.assertIn("<Gather",xml); self.assertIn('input="speech"',xml); self.assertIn("Voice Companion",xml)
    def test_spoken_turn_gets_dataset_reply(self):
        code,xml,_=self.post("/voice/turn",{"CallSid":"CA2","SpeechResult":"I always mess up and nobody ever listens to me"})
        self.assertEqual(code,200); self.assertIn("<Say",xml); self.assertIn("<Gather",xml)
        import re,html,csv
        said=html.unescape(re.search(r"<Say[^>]*>(.*?)</Say>",xml).group(1))
        corpus=[r["text"] for r in csv.DictReader(open(ROOT/"data"/"response_corpus.csv",encoding="utf-8"))]
        self.assertTrue(any(c in said for c in corpus))
    def test_calls_do_not_share_memory(self):
        self.post("/voice/turn",{"CallSid":"A","SpeechResult":"I am worried about my project deadline tomorrow"})
        from vc import phone
        self.assertEqual(len(phone.SESSIONS["A"]["memories"]),1)
        self.post("/voice/turn",{"CallSid":"B","SpeechResult":"Hello there"})
        self.assertEqual(len(phone.SESSIONS["B"]["memories"]),1); self.assertEqual(app.MEMORIES,[])
    def test_silence_then_hangup_and_goodbye(self):
        for _ in range(2): self.assertIn("<Gather",self.post("/voice/turn",{"CallSid":"S"})[1])
        self.assertIn("<Hangup/>",self.post("/voice/turn",{"CallSid":"S"})[1])
        self.assertIn("<Hangup/>",self.post("/voice/turn",{"CallSid":"G","SpeechResult":"okay bye"})[1])
    def test_signature_validation(self):
        from vc import phone
        os.environ["TWILIO_AUTH_TOKEN"]="secret"; params={"CallSid":"CA9","SpeechResult":"hi"}
        self.assertEqual(self.post("/voice/turn",params,{"X-Twilio-Signature":"bad"})[0],403)
        url=f"http://127.0.0.1:{self.server.server_port}/voice/turn"
        sig=base64.b64encode(hmac.new(b"secret",(url+"".join(k+params[k] for k in sorted(params))).encode(),hashlib.sha1).digest()).decode()
        self.assertEqual(self.post("/voice/turn",params,{"X-Twilio-Signature":sig})[0],200)


class PhoneCallFlowTests(PhoneTests):
    """The call script: greeting, small-talk first turn, per-turn emotion log, record mode (voice tone), hang-up."""
    def tearDown(self):
        os.environ.pop("PHONE_MODE",None); super().tearDown()
    def test_exact_greeting(self):
        xml=self.post("/voice/incoming",{"CallSid":"CA10"})[1]
        self.assertIn("Welcome to Voice Companion call. How is your day?",xml)
    def test_first_answer_is_small_talk_then_emotion_is_logged(self):
        from vc import phone
        self.post("/voice/turn",{"CallSid":"CA11","SpeechResult":"My friend did it once, so it will definitely work for me, and I am so happy"})
        self.post("/voice/turn",{"CallSid":"CA11","SpeechResult":"I am really worried about my deadline tomorrow"})
        t=phone.SESSIONS["CA11"]["log"]["turns"]
        self.assertEqual(t[0]["blind_spots"],[])                       # no reasoning challenge on the answer to "how is your day?"
        self.assertTrue(all(k in t[1] for k in ("you_said","text_emotion","fused_emotion","companion_reply")))
        calls=json.loads(urllib.request.urlopen(self.base+"/api/calls",timeout=5).read())["calls"]
        self.assertEqual(len(calls[-1]["turns"]),2)
    def test_caller_hangup_ends_session_without_reply(self):
        self.post("/voice/turn",{"CallSid":"CA12","SpeechResult":"hello"})
        xml=self.post("/voice/turn",{"CallSid":"CA12","CallStatus":"completed"})[1]
        self.assertIn("<Hangup/>",xml); self.assertNotIn("<Say",xml)
    def test_record_mode_uses_recording_transcript_and_voice(self):
        import numpy as np
        from unittest import mock
        from vc import phone, phone_audio as PA
        os.environ["PHONE_MODE"]="record"
        self.assertIn("<Record",self.post("/voice/incoming",{"CallSid":"CA13"})[1])
        t=np.arange(8000*3)/8000.0; y=(0.15*np.sin(2*np.pi*190*t)).astype(np.float32); wav=PA.to_pcm16_wav(y,8000)
        with mock.patch.object(app.VCPA,"fetch_recording",return_value=wav), mock.patch.object(app.VCPA,"delete_recording"), \
             mock.patch.object(app.VCGEM,"transcribe",return_value=("I feel really tired and sad today",None)):
            code,xml,_=self.post("/voice/turn",{"CallSid":"CA13","AccountSid":"AC1","RecordingUrl":"https://api.twilio.com/rec/RE1","CallStatus":"in-progress"})
        self.assertEqual(code,200); self.assertIn("<Record",xml)
        turn=phone.SESSIONS["CA13"]["log"]["turns"][0]
        self.assertEqual(turn["you_said"],"I feel really tired and sad today"); self.assertIsNotNone(turn["voice_emotion"])
    def test_wav_decoding_pcm16_and_mulaw(self):
        import numpy as np, struct
        from vc import phone_audio as PA
        y=(0.3*np.sin(2*np.pi*200*np.arange(4000)/8000)).astype(np.float32)
        y2,sr=PA.decode_wav(PA.to_pcm16_wav(y,8000)); self.assertEqual(sr,8000); self.assertAlmostEqual(float(np.abs(y2-y).max()),0,places=3)
        ul=bytes([0xFF,0x7F,0x00,0x80]*100); hdr=b"RIFF"+struct.pack("<I",36+len(ul))+b"WAVEfmt "+struct.pack("<IHHIIHH",16,7,1,8000,8000,1,8)+b"data"+struct.pack("<I",len(ul))+ul
        y3,_=PA.decode_wav(hdr); self.assertEqual(len(y3),400); self.assertAlmostEqual(float(y3[0]),0,places=2)
        f=PA.prosody(y,8000,"hello there my friend"); self.assertGreater(f["pitch_median_hz"],150); self.assertGreater(f["rms"],0.1)


class VoiceModelTests(unittest.TestCase):
    def test_trained_voice_model_overrides_heuristic(self):
        out=app.process("I want to talk about my week",None,False,{"pitch_median_hz":150,"pitch_variation_hz":10,"rms":.03,"speaking_rate_wpm":120,"duration_seconds":4},{"label":"sad","confidence":.8,"source":"trained_ravdess_model"})
        self.assertEqual(out["speech_emotion"]["label"],"sad"); self.assertIn("Trained speech-emotion",out["speech_emotion"]["delivery"])
    def test_transcribe_returns_voice_model_even_without_gemini(self):
        from http.server import ThreadingHTTPServer
        server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler); th=threading.Thread(target=server.serve_forever,daemon=True); th.start()
        try:
            with patch.object(app.VCSPEECH,"predict_wav",return_value={"label":"happy","confidence":.7}), patch.object(app.VCGEM,"transcribe",return_value=(None,"Gemini is not configured.")):
                req=urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/transcribe",data=json.dumps({"audio_data":"ZmFrZWF1ZGlv"}).encode(),headers={"Content-Type":"application/json"},method="POST")
                body=json.loads(urllib.request.urlopen(req,timeout=3).read().decode())
            self.assertEqual(body["voice_model"]["label"],"happy"); self.assertIn("error",body)
        finally: server.shutdown(); server.server_close(); th.join(timeout=2)
    def test_feature_extractor_and_training_path_run_on_audio(self):
        import numpy as np, io, wave
        from vc import speech_features as SF
        t=np.arange(32000)/16000; y=(0.3*np.sin(2*np.pi*220*t)).astype(np.float32)
        buf=io.BytesIO(); w=wave.open(buf,"wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((y*32767).astype("<i2").tobytes()); w.close()
        v=SF.extract(SF.read_wav(buf.getvalue())); self.assertEqual(v.shape,(50,)); self.assertTrue(np.isfinite(v).all())
    def test_persistent_memory_is_opt_in(self):
        self.assertFalse(app.PERSIST)

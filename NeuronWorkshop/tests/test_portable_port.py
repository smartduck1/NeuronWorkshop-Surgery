"""Foreground events, prompts and waveform integrity must remain model independent."""
import concurrent.futures, math, tempfile, unittest
from pathlib import Path

import numpy as np

from wsp_tools.wsp_live_port import (LoopActionScheduler, WspInlineCoProcessor,
    WspPortShared, WspLivePortClient, RollingNoteStore, encode_text_vec)
from wsp_tools.wsp_prompt_tuner import run_audit, snapshot_prompts, rollback_snapshot
from wsp_tools.tts_xray_opt import compare_audio,snr_db


class PortTests(unittest.TestCase):
    def test_ack_conflict_isolation(self):
        arrivals=[]
        def receive(row):
            arrivals.append(row)
            row["payload"]["x"][0]=-1
            return {"accepted":row["id"] if len(arrivals)>1 else False}
        port=WspPortShared(receive,topic="demo")
        initial=port.telemetry()
        payload={"x":[1]}
        with self.assertRaises(ValueError):
            port.publish("vector",payload)
        self.assertEqual(port.telemetry(),initial)
        sent=port.publish("vector",payload,after=initial["head"])
        self.assertEqual(arrivals[0]["id"],sent["id"])
        payload["x"][0]=9
        sent["payload"]["x"][0]=3
        with self.assertRaises(ValueError):
            port.publish("vector",payload,after=initial["head"])
        self.assertEqual(port.telemetry()["values"],{"vector":{"x":[1]}})
        self.assertEqual(len(arrivals),2)

    def test_chain(self):
        seen=[]
        def receive(row):
            with self.assertRaises(ValueError):
                port.publish("nested",row)
            seen.append(row)
            return {"accepted":row["id"]}
        port=WspPortShared(receive)
        head=port.telemetry()["head"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:
            list(pool.map(lambda i:port.publish("x",i),range(30)))
        for i,row in enumerate(seen):
            self.assertEqual(row["sequence"],i+1)
            self.assertEqual(head,row["parent"])
            head=row["id"]
        self.assertEqual(port.telemetry()["head"],head)

    def test_notes_durable_bounded_unicode(self):
        with tempfile.TemporaryDirectory()as tmp:
            p=Path(tmp)/"vault.db"
            with RollingNoteStore(p,2)as store:
                client=WspLivePortClient(width=80,notes=store)
                client.push_entrance("red α")
                client.push_entrance("green β")
                client.push_entrance("green β")
                client.push_entrance("café 蓝",bind_fast_key="tag",alpha_override=[1,0])
                client.push_entrance("transient",write_note=False)
                client.tune_knobs({"alpha":0.3})
                client.tune_knobs({"gain":1.0})
                self.assertEqual(client.read_telemetry()["values"]["parameters"],dict(alpha=0.3,gain=1.))
                client.arm_sim_body()
                self.assertEqual(store.recall("green"),["green β"])
                self.assertEqual(store.recall("red"),[])
            with RollingNoteStore(p,2)as store:
                self.assertEqual(store.recall("cafe\u0301"),["café 蓝"])
                self.assertEqual(store.recall("transient"),[])
            vec=encode_text_vec("Blue sky",66)
            self.assertAlmostEqual(np.linalg.norm(vec),1.,places=7)
            self.assertNotEqual(vec[:32],vec[32:64])

    def test_diagnostics(self):
        cop=WspInlineCoProcessor()
        for text,want in (("5.3 - 2.1",3.2),("SQRT(9)",3.),("-3 * -2",6.),("2/3",2/3)):
            row=cop.execute_tag("calc",text)
            self.assertAlmostEqual(want,row["result"])
            self.assertTrue(row["verified"])
        before=cop.port.read_telemetry()
        for text in ("1/0","1+2;3","1e6-2","sqrt(-2)","999999999999.00001 - 999999999999"):
            with self.assertRaises(ValueError):
                cop.execute_tag("calc",text)
        self.assertEqual(cop.port.read_telemetry(),before)
        self.assertFalse(cop.execute_tag("syntax","f(x[")["verified"])
        cop.bind_scheduler(LoopActionScheduler())
        self.assertTrue(cop.execute_tag("timer","start blue 10s")["result"][0])
        cop.register("sumlen",len,verify=lambda payload,r:len(payload)==r)
        self.assertTrue(cop.execute_tag("sumlen","abcdef")["verified"])
        cop.register("bad",len,verify=lambda *_:False)
        cop.register("unsafe",len)
        for tag in ("bad","unsafe","py","shell"):
            with self.assertRaises(ValueError):
                cop.execute_tag(tag,"123")
        with self.assertRaises(ValueError):cop.register("calc",len)

    def test_text_assets(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp)
            base=root/"inputs"
            (base/"lang").mkdir(parents=True)
            raw=b"\xef\xbb\xbfA\r\na\r\n"
            path=base/"lang"/"a.txt"
            path.write_bytes(raw)
            names=["lang/a.txt"]
            audit=run_audit(base,names,encode=str.split,limit=3,reserve=2)[0]
            self.assertEqual(audit["duplicate_lines"],1)
            self.assertFalse(audit["fits"]or audit["estimated"])
            saved=snapshot_prompts(base,names,root/"save")
            path.write_text("new",encoding="utf-8")
            self.assertEqual(saved,rollback_snapshot(root/"save",root/"redo"))
            self.assertEqual((root/"redo"/names[0]).read_bytes(),raw)
            (root/"save"/"assets"/names[0]).write_bytes(b"wrong")
            with self.assertRaises(ValueError):rollback_snapshot(root/"save",root/"bad")
            self.assertFalse((root/"bad").exists())
            with self.assertRaises(ValueError):snapshot_prompts(base,["../a"],root/"bad")

    def test_audio_keeps_tail(self):
        ref=np.linspace(0,.9,32)
        out=ref.copy()
        out[-1]=1.
        result=compare_audio(ref,out,sample_rate=8000,window=10,hop=8)
        self.assertTrue(result["aligned"])
        self.assertEqual(result["clip_fraction"],1/32)
        self.assertGreater(result["relative_spectrum_error"],0)
        self.assertTrue(math.isfinite(result["snr_db"]))
        result=compare_audio(ref,out[:-1],sample_rate=8000)
        self.assertFalse(result["aligned"])
        self.assertIsNone(result["rmse"])
        with self.assertRaises(ValueError):snr_db(ref,out[:-1])
        with self.assertRaises(ValueError):snr_db(ref,np.full(32,np.nan))

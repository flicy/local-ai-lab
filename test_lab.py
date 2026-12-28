from assistant import lookup, Assistant
from lab import ROOT
import unittest,os
class LocalTest(unittest.TestCase):
    def test_sources(self):
        for q,label in [('断网','部署'),('切片','检索'),('LoRA','微调'),('测试集','评测')]:
            self.assertEqual(lookup(q)[0][0],label)
        self.assertEqual(lookup('海水的盐度','检索'),[])
    @unittest.skipUnless(os.getenv('RUN_MLX'),'set RUN_MLX=1 to load both models')
    def test_loaded(self):
        app=Assistant()
        self.assertIsNotNone(app.router)
        for q in ['LoRA 是什么？','微调效果如何？','测试集为什么要独立？','如何断网运行？','海水的盐度']:
            r=app.ask(q)
            print(q,r['route'],r['answer'])
            self.assertTrue(r['answer'])
            if q=='海水的盐度':self.assertFalse(r['evidence'])
            else:self.assertIn(r['answer'],r['evidence'][0][3])
if __name__=='__main__':unittest.main()

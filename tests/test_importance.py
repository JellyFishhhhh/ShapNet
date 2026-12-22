import csv,json,tempfile,unittest
from pathlib import Path
import torch
from shapnet.models import build_mil
from shapnet.importance import teacher_importance
from shapnet.__main__ import run
from shapnet.io import load_checkpoint,save_checkpoint

class ImportanceTests(unittest.TestCase):
 def test_attention_is_full_bag_pooling_weight(self):
  for name in ('attmil','rrtmil'):
   with self.subTest(name=name):
    torch.manual_seed(17)
    model=build_mil({'name':name,'input_dim':8,'dropout':.25}); model.eval()
    bag=torch.randn(1,37,8)
    with torch.no_grad():
     logits,expected=model.network(bag,return_attn=True,no_norm=False)
    actual=teacher_importance(model,bag,'attention')
    self.assertEqual(actual.shape,(37,));self.assertFalse(actual.requires_grad)
    torch.testing.assert_close(actual,expected.reshape(-1))
    torch.testing.assert_close(actual.sum(),torch.tensor(1.))
    torch.testing.assert_close(model(bag),logits)
    self.assertTrue(all(p.grad is None for p in model.parameters()))
    one=teacher_importance(model,torch.randn(1,1,8),'attention')
    torch.testing.assert_close(one,torch.ones(1))
 def test_gradient_semantics_preserved(self):
  model=build_mil({'name':'attmil','input_dim':8,'dropout':0.}); model.eval()
  x=torch.randn(1,12,8).requires_grad_(True)
  grad,=torch.autograd.grad(model(x)[0,1],x)
  torch.testing.assert_close(teacher_importance(model,x,'gradient'),grad.norm(dim=-1).squeeze(0))
 def test_unsupported_model_does_not_fallback(self):
  model=build_mil({'name':'meanmil','input_dim':8,'dropout':0.})
  with self.assertRaisesRegex(ValueError,'supported only'):teacher_importance(model,torch.randn(1,12,8),'attention')
 def test_attention_pipeline_and_cache_identity(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);manifest=root/'manifest.csv'
   with manifest.open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['slide_id','patient_id','label','feature_path'])
    for i in range(24):
     p=root/f'{i}.pt';torch.save(torch.randn(12,8),p)
     w.writerow([f's{i}',f'p{i}',i%2,str(p)])
   c={'manifest':str(manifest),'output_dir':str(root/'run'),'folds':3,'run_folds':[0],
      'val_ratio':.25,'mil_epochs':1,'student_epochs':1,'importance_method':'attention',
      'block_size':5,'mil':{'name':'attmil','input_dim':8,'dropout':0.},
      'student':{'input_dim':8,'kind':'context_mlp','hidden_dim':16},'student_loss':'pairwise'}
   config=root/'c.json';config.write_text(json.dumps(c))
   run(config,['teacher','targets','student','evaluate'])
   fold=root/'run/fold_0';cache=load_checkpoint(fold/'targets.pt')
   self.assertEqual(cache['method'],'final_mil_softmax_attention')
   for item in cache['targets'].values():torch.testing.assert_close(item['values'].sum(),torch.tensor(1.))
   # A previously generated gradient cache must never be used as attention labels.
   cache['method']='positive_logit_input_gradient_l2';save_checkpoint(fold/'targets.pt',cache)
   (fold/'student.pt').unlink()
   with self.assertRaisesRegex(ValueError,'target method'):run(config,['student'])

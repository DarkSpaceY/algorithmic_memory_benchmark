import unittest
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"PyTorch not installed")
class TorchTests(unittest.TestCase):
    def test_loader_model_and_loss(self):
        from amb.dataset import AlgorithmicDataset,make_loader
        from amb.models import create_model
        from amb.runner import causal_loss,greedy_completion
        from amb.metrics import causal_token_accuracy
        torch.set_num_threads(1);torch.manual_seed(42)
        ds=AlgorithmicDataset(tasks=["copy","reverse"],num_samples=4,size_range=(2,5))
        batch=next(iter(make_loader(ds,batch_size=4)))
        self.assertEqual(batch["input_ids"].shape,batch["labels"].shape)
        self.assertTrue(torch.all(batch["labels"][batch["attention_mask"]==0]==-100))
        for i,p in enumerate(batch["prompt_lengths"]): self.assertTrue(torch.all(batch["labels"][i,:p]==-100))
        model=create_model("tiny_transformer",width=16,heads=2,layers=1,max_context=256)
        opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
        logits=model(batch["input_ids"],batch["attention_mask"])
        loss=causal_loss(logits,batch["labels"]);self.assertTrue(torch.isfinite(loss))
        loss.backward();self.assertIsNotNone(model.token.weight.grad);opt.step()
        self.assertIsNotNone(causal_token_accuracy(logits,batch["labels"]))
        model.eval()
        ids=batch["input_ids"][:1].clone();p=int(batch["prompt_lengths"][0]);modified=ids.clone()
        modified[:,p:]=(modified[:,p:]+1)%262
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(ids)[:,:p],model(modified)[:,:p],atol=1e-6))
        self.assertLessEqual(len(greedy_completion(model,ds.tokenizer.prompt(ds.sample(0)),4)),4)

    def test_multiworker_determinism(self):
        import socket
        try:
            with socket.socket(socket.AF_UNIX): pass
        except (PermissionError, OSError):
            self.skipTest("host disallows Unix sockets used by PyTorch multiprocessing")
        from amb.dataset import AlgorithmicDataset,make_loader
        ds=AlgorithmicDataset(tasks="copy",num_samples=12,size_range=(2,10))
        for a,b in zip(make_loader(ds,3,num_workers=0),make_loader(ds,3,num_workers=2)):
            self.assertTrue(torch.equal(a["input_ids"],b["input_ids"]))

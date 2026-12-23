import torch,pytest,sys,inspect
original=torch.testing.assert_close
def record(actual,expected,**kw):
    original(actual,expected,**kw)
    name=inspect.currentframe().f_back.f_code.co_name
    if name.startswith("test_real_npu_mhc_"):
        diff=(actual.double().cpu()-expected.double().cpu()).abs() if actual.device.type=='cpu' else (actual.cpu().double()-expected.cpu().double()).abs()
        print('MEASURE',name,actual.device,actual.dtype,tuple(actual.shape),kw,'abs_max',diff.max().item(),'mae',diff.mean().item(),'violations',(diff>kw['atol']+kw['rtol']*expected.cpu().double().abs()).sum().item(),flush=True)
torch.testing.assert_close=record
sys.exit(pytest.main(sys.argv[1:]))

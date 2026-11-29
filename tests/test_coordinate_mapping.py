from pathlib import Path
import ast,unittest,sys,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'src/model.py'
tree=ast.parse(SOURCE.read_text(encoding='utf8'))
names=['line_origin','trace_origin','line_scale','trace_scale','line_offset','trace_offset']
namespace={'np':np,'math':math}
for node in tree.body:
    if isinstance(node,ast.FunctionDef) and node.name in ['_validate_well_mapping','_validate_well_mapping_args','map_wells_to_volume','auto_calibrate_wells']:
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE),'exec'),namespace)
class MappingTests(unittest.TestCase):
    def test_all_mapping_defaults_require_explicit_values(self):
        for func in ['map_wells_to_volume','auto_calibrate_wells']:
            node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==func)
            defaults=dict(zip([a.arg for a in node.args.args][-len(node.args.defaults):],node.args.defaults))
            for name in names:self.assertEqual(ast.literal_eval(defaults[name]),None,(func,name))
    def test_missing_mapping_rejected(self):
        with self.assertRaisesRegex(ValueError,'coordinate mapping'):
            namespace['map_wells_to_volume']([[2,3]],8,8,verbose=False)
    def test_explicit_mapping_keeps_original_arithmetic(self):
        actual=namespace['map_wells_to_volume']([[2,3],[3,4]],8,8,one_based=False,
            line_origin=0,trace_origin=0,line_scale=1,trace_scale=1,line_offset=0,trace_offset=0,verbose=False)
        np.testing.assert_array_equal(actual,[[2,3],[3,4]])
    def test_validation_is_conditional(self):
        from types import SimpleNamespace
        check=namespace['_validate_well_mapping_args']
        check(SimpleNamespace(wells_xlsx='',**{'wells_'+k:None for k in names}))
        with self.assertRaisesRegex(ValueError,'coordinate mapping'):
            check(SimpleNamespace(wells_xlsx='user_wells.xlsx',**{'wells_'+k:None for k in names}))
    def test_invalid_scales_rejected(self):
        for scale in [0,float('nan'),float('inf')]:
            with self.assertRaisesRegex(ValueError,'coordinate mapping'):
                namespace['map_wells_to_volume']([[2,3]],8,8,line_origin=0,trace_origin=0,line_scale=scale,trace_scale=1,line_offset=0,trace_offset=0,verbose=False)
if __name__=='__main__':unittest.main()

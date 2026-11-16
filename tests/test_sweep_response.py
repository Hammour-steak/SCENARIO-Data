import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

spec=importlib.util.spec_from_file_location('sweep_response',Path(__file__).parents[1]/'benchmark/sweep_response.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def arrays():
    g=np.zeros((3,5,2,2));g[1,...,0]=10;g[2,...,1]=20
    return g


def group(base='a',parameter='mass',target='A',levels=2):
    tag=base+'_'+parameter+'_'+str(target)
    return dict(base_id=base,parameter=parameter,target_object_id=target,
                object_ids=['A','B'],base=dict(case_id=base+'_base',value=1.),
                levels=[dict(case_id=tag+'_'+str(i),value=i+2.) for i in range(levels)])


def scored(g,score,error=None):
    return dict(base_id=g['base_id'],parameter=g['parameter'],target_object_id=g['target_object_id'],
                status='measurable',S=score,E=1-score if error is None else error,
                failure_fraction=0.)


class ScoreGroupTests(unittest.TestCase):
    def close(self,actual,expected,tol=1e-9):
        self.assertIsNotNone(actual)
        self.assertLessEqual(abs(actual-expected),tol,f'{actual} != {expected}')

    def test_response_boundaries(self):
        for scale,error,score in [(1,0,1),(0,1,0),(.5,.5,.5),(1.5,.5,.5),(2,1,0),(-1,2,0)]:
            with self.subTest(scale=scale):
                g=arrays();r=m.score_group(g,g*scale,min_support=2)
                self.close(r['E'],error);self.close(r['S'],score)

    def test_common_offset_and_scale_and_endpoint_permutation(self):
        g=arrays();p=g*.7+7
        a=m.score_group(g,p,min_support=2)
        b=m.score_group(g[[0,2,1]]*3,p[[0,2,1]]*3,min_support=2)
        self.close(a['S'],.7);self.close(a['S'],b['S'])

    def test_missing_prediction_does_not_shrink_gt_support(self):
        g=arrays();p=g.copy();p[1,2,0]=np.nan
        r=m.score_group(g,p,min_support=2)
        self.assertEqual(r['status'],'tracking_incomplete');self.assertIsNone(r['S'])

    def test_gt_support_equal_object_weight(self):
        g=arrays();g[1,3:,0]=np.nan
        p=g*.5;r=m.score_group(g,p,min_support=2)
        self.close(r['S'],.5)
        self.assertEqual(m.score_group(g,p,min_support=3)['status'],'gt_support_insufficient')

    def test_first_frame_excluded(self):
        g=arrays();p=g.copy();p[:,0]=100000
        self.assertEqual(m.score_group(g,p,min_support=2)['S'],1)

    def test_orthogonal_response_error(self):
        g=arrays();g[2,...,1]=0;g[2,...,0]=10
        p=g.copy();p[1:,...,1]=10
        r=m.score_group(g,p,min_support=2)
        self.close(r['S'],0)

    def test_zero_gt_and_zero_prediction_match(self):
        g=arrays()*0
        r=m.score_group(g,g)
        self.assertEqual((r['status'],r['S'],r['E']),('measurable',1,0))

    def test_weak_response_and_no_response_are_compatible(self):
        g=np.zeros((3,5,1,2));g[1:,1:,:,0]=.2
        r=m.score_group(g,np.zeros_like(g),response_floor_px=2)
        self.close(r['S'],.9)
        self.assertEqual(r['normalizer_px'],2)
        self.assertEqual(m.score_group(g,g,response_floor_px=2)['S'],1)

    def test_false_motion_when_gt_is_static_is_penalized(self):
        g=np.zeros((3,5,1,2));p=g.copy();p[1:,1:,:,0]=1
        self.assertEqual(m.score_group(g,p,response_floor_px=2)['S'],.5)
        p[1:,1:,:,0]=2
        self.assertEqual(m.score_group(g,p,response_floor_px=2)['S'],0)

    def test_short_gt_support_is_reported_not_excluded(self):
        g=arrays();g[1,2:,0]=np.nan
        r=m.score_group(g,g)
        self.assertEqual((r['status'],r['S']),('measurable',1))
        self.assertEqual(r['support_frames'][0][0],1)
        self.assertEqual(m.score_group(g,g,min_support=2)['status'],'gt_support_insufficient')

    def test_no_gt_support_cannot_be_invented(self):
        g=arrays();g[1,1:,0]=np.nan
        r=m.score_group(g,g)
        self.assertEqual(r['status'],'gt_support_insufficient');self.assertIsNone(r['S'])

    def test_out_of_view_frames_do_not_define_support_from_prediction(self):
        g=arrays();g[1,3:,0]=np.nan;p=g.copy();p[1,3:,0]=1e9
        self.assertEqual(m.score_group(g,p)['S'],1)
        p[1,1,0]=np.nan
        self.assertEqual(m.score_group(g,p)['status'],'tracking_incomplete')

    def test_floor_scales_with_image_coordinates(self):
        g=np.zeros((3,5,1,2));g[1:,1:,:,0]=.2;p=g*.5
        a=m.score_group(g,p,response_floor_px=2)
        b=m.score_group(g*3,p*3,response_floor_px=6)
        self.close(a['S'],b['S'])

    def test_floor_boundary_is_continuous(self):
        for s in [1.999999,2,2.000001]:
            g=np.zeros((3,5,1,2));g[1:,1:,:,0]=s
            result=m.score_group(g,g*.5,response_floor_px=2)
            self.close(result['S'],.5,1e-6)

    def test_absent_frames_are_failures_and_keep_base(self):
        gt=np.zeros((3,5,1,2));gt[1,...,0]=10;gt[2,...,0]=20
        pred=gt.copy();vis=np.ones((3,5,1),dtype=int)
        pred[1,2,0]=np.nan;vis[1,2,0]=0
        result=m.score_group(gt,pred,predicted_visibility=vis)
        self.assertEqual(result['status'],'measurable')
        self.close(result['failure_fraction'],1/8)
        self.close(result['E'],np.sqrt(1/8))
        self.close(result['S'],1-np.sqrt(1/8))

    def test_unknown_tracking_is_not_absence(self):
        gt=np.zeros((3,5,1,2));pred=gt.copy();pred[1,2,0]=np.nan
        self.assertEqual(m.score_group(gt,pred)['status'],'tracking_incomplete')

    def test_all_absent_is_zero_not_dropped(self):
        gt=np.zeros((3,5,1,2));pred=np.full_like(gt,np.nan);vis=np.zeros((3,5,1),int)
        result=m.score_group(gt,pred,predicted_visibility=vis)
        self.assertEqual((result['status'],result['E'],result['S']),('measurable',1,0))

    def test_missing_high_response_frames_cannot_reward_zero_response(self):
        gt=np.zeros((3,4,1,2),dtype=float)
        gt[1:,1:,0,0]=np.array([1.,1.,10.])
        pred=np.zeros_like(gt)
        visibility=np.ones(gt.shape[:-1],dtype=np.int8)
        pred[1:,3,0]=np.nan
        visibility[1:,3,0]=0
        result=m.score_group(gt,pred,response_floor_px=1.,predicted_visibility=visibility)
        self.assertEqual(result['S'],0.)
        self.assertGreaterEqual(result['E'],1.)

    def test_all_unidentifiable_targets_receive_zero_group_score(self):
        gt=np.zeros((3,4,1,2),dtype=float)
        gt[1:,1:,0,0]=np.array([1.,1.,10.])
        pred=np.full_like(gt,np.nan)
        result=m.score_group(gt,pred,response_floor_px=1.,predicted_visibility=np.zeros(gt.shape[:-1],dtype=np.int8))
        self.assertEqual(result['S'],0.)
        self.assertGreaterEqual(result['E'],1.)

    def test_any_number_of_levels_preserves_response_formula(self):
        for levels in [1,2,3,7]:
            with self.subTest(levels=levels):
                gt=np.zeros((levels+1,6,2,2))
                gt[1:,:,:,0]=np.arange(1,levels+1)[:,None,None]*5
                pred=gt*.75+100
                r=m.score_group(gt,pred)
                self.close(r['S'],.75);self.close(r['E'],.25)
                order=[0]+list(range(levels,0,-1))
                self.close(m.score_group(gt[order],pred[order])['S'],r['S'])

    def test_many_levels_use_one_gt_scale_and_rms_before_clipping(self):
        amplitudes=np.array([2.,3.,5.,10.])
        errors=np.array([1.,0.,2.,8.])
        gt=np.zeros((5,5,1,2));gt[1:,:,:,0]=amplitudes[:,None,None]
        pred=gt.copy();pred[1:,:,:,0]+=errors[:,None,None]
        result=m.score_group(gt,pred)
        expected=np.sqrt(np.mean(errors**2))/np.sqrt(np.mean(amplitudes**2))
        self.close(result['E'],expected);self.close(result['S'],1-expected)

    def test_multiple_levels_double_failure_counts_once_per_pair(self):
        gt=np.zeros((5,5,1,2))
        pred=gt.copy();vis=np.ones(gt.shape[:-1],int)
        pred[:,1,0]=np.nan;vis[:,1,0]=0
        result=m.score_group(gt,pred,predicted_visibility=vis)
        self.assertEqual(result['failure_fraction'],.25)
        self.assertEqual(result['E'],.5)


class AggregationTests(unittest.TestCase):
    def close(self,actual,expected):
        self.assertIsNotNone(actual)
        self.assertLessEqual(abs(actual-expected),1e-9,f'{actual} != {expected}')

    def test_parameter_target_base_hierarchy_prevents_overweighting(self):
        groups=[group(target='A'),group(target='B',levels=5),
                group(parameter='friction',levels=1),group(base='b')]
        rows=[scored(g,s) for g,s in zip(groups,[0.,1.,.8,.2])]
        r=m.aggregate_groups(groups,rows)
        # base a: mean(mean(0,1),.8)=.65; base b=.2, equal base mean=.425
        self.close(r['S'],.425)
        self.close(r['per_base'][0]['S'],.65)
        self.assertEqual((r['scored_groups'],r['status']),(4,'complete'))

    def test_aggregation_averages_scores_not_one_minus_mean_error(self):
        groups=[group(),group(base='b')]
        result=m.aggregate_groups(groups,[scored(groups[0],0,2),scored(groups[1],1,0)])
        self.assertEqual((result['S'],result['E']),(.5,1))

    def test_pending_parameter_leaves_score_open(self):
        groups=[group(),group(parameter='friction'),group(base='b')]
        result=m.aggregate_groups(groups,[scored(groups[0],.8),scored(groups[2],.4)])
        self.assertIsNone(result['S']);self.assertIsNone(result['E'])
        self.assertEqual(len(result['pending']),1)

    def test_gt_invalid_remains_pending(self):
        g=group()
        row=dict(base_id='a',parameter='mass',target_object_id='A',status='gt_support_insufficient')
        r=m.aggregate_groups([g],[row])
        self.assertIsNone(r['S'])

    def test_current_one_parameter_per_base_is_exact_flat_mean(self):
        groups=[group(base=str(i),levels=2) for i in range(60)]
        rng=np.random.default_rng(123);values=rng.random(60)
        r=m.aggregate_groups(groups,[scored(g,s) for g,s in zip(groups,values)])
        self.assertEqual(r['S'],float(np.mean(values)))
        self.assertEqual(r['E'],float(np.mean(1-values)))

    def test_score_reads_reference_and_observations(self):
        import json
        from benchmark.score_sweep import score
        groups=[group(levels=3),group(parameter='friction',levels=1)]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'sweep'/'gt').mkdir(parents=True);(root/'observations'/'method').mkdir(parents=True)
            (root/'sweep'/'protocol.json').write_text(json.dumps(dict(min_mask_area_px=16,min_support=1,response_floor_px=1.)))
            for g in groups:
                for k,c in enumerate([g['base']]+g['levels']):
                    centers=np.zeros((4,2,2));centers[:,:,0]=k*10
                    np.savez(root/'sweep'/'gt'/(c['case_id']+'.npz'),centers=centers,area=np.full((4,2),30))
                    np.savez(root/'observations'/'method'/(c['case_id']+'.npz'),
                             centers=centers*.5,visibility=np.ones((4,2),int))
            summary,rows=score(root,root/'observations',['method'],groups)
            self.assertEqual(summary[0]['S'],.5);self.assertEqual(len(rows),2)
            (root/'observations'/'method'/(groups[1]['levels'][0]['case_id']+'.npz')).unlink()
            summary,_=score(root,root/'observations',['method'],groups)
            self.assertIsNone(summary[0]['S']);self.assertEqual(summary[0]['status'],'pending')


if __name__=='__main__':
    unittest.main()

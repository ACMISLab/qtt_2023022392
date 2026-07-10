/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1017
 * Dataset record id: teacher::codenet_23d0567350455bf3_simple_seed::grounded_direct_v1
 * sample_id: codenet_23d0567350455bf3_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
float min_t_fp(const float *wh, float *out) {
  float W = wh[0];
  float H = wh[1];
  int Hi = (int)H;
  int start = Hi / 2;
  float half = W * 0.5f;
  float half_floor = (float)(int)half;
  float half_ceil = half_floor + (half > half_floor ? 1.0f : 0.0f);
  float res = 1e30f;
  for (int l = start; l < Hi; ++l) {
    float lf = (float)l;
    float S_head = W * (H - lf);
    float S_larger = lf * half_ceil;
    float S_smaller = lf * half_floor;
    float S_max = (S_head > S_larger) ? S_head : S_larger;
    float S_min = (S_head < S_smaller) ? S_head : S_smaller;
    float dS = S_max - S_min;
    res = (dS < res) ? dS : res;
    out[0] = res;
  }
  return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float min_t_fp(const float *wh, float *out)
{
  float W = wh[0];
  float H = wh[1];
  int Hi = (int)H;
  int start = Hi / 2;
  float half = W * 0.5f;
  float half_floor = (float)(int)half;
  float half_ceil = half_floor + (half > half_floor ? 1.0f : 0.0f);
  const float init = 1e30f;

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
  vfloat32m1_t vbest = __riscv_vfmv_v_f_f32m1(init, vlmax);

  int l = start;
  while (l < Hi) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(Hi - l));

    vuint32m1_t voffs = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vli_u = __riscv_vadd_vx_u32m1(voffs, (unsigned int)l, vl);
    vfloat32m1_t vlf = __riscv_vfcvt_f_xu_v_f32m1(vli_u, vl);

    vfloat32m1_t vhead =
        __riscv_vfsub_vv_f32m1(__riscv_vfmv_v_f_f32m1(W * H, vl), __riscv_vfmul_vf_f32m1(vlf, W, vl), vl);
    vfloat32m1_t vlarger = __riscv_vfmul_vf_f32m1(vlf, half_ceil, vl);
    vfloat32m1_t vsmaller = __riscv_vfmul_vf_f32m1(vlf, half_floor, vl);

    vfloat32m1_t vmax = __riscv_vfmax_vv_f32m1(vhead, vlarger, vl);
    vfloat32m1_t vmin = __riscv_vfmin_vv_f32m1(vhead, vsmaller, vl);
    vfloat32m1_t vds = __riscv_vfsub_vv_f32m1(vmax, vmin, vl);

    vbest = __riscv_vfmin_vv_f32m1(vbest, vds, vl);
    l += (int)vl;
  }

  float res = init;
  if (start < Hi) {
    vfloat32m1_t vred = __riscv_vfredmin_vs_f32m1_f32m1(vbest, __riscv_vfmv_v_f_f32m1(init, vlmax), vlmax);
    res = __riscv_vfmv_f_s_f32m1_f32(vred);
    out[0] = res;
  }
  return res;
}

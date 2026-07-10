/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3753
 * Dataset record id: teacher::codenet_905e66e85ac5895b_simple_seed::grounded_direct_v1
 * sample_id: codenet_905e66e85ac5895b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int calc_area(const float *restrict map, int start_point, int end_point) {
  int base = 0;
  double sum = 0.0;

  for (int i = start_point + 1; i <= end_point; ++i) {
    float prev = map[i - 1];
    float curr = map[i];

    int inc = (curr < prev);
    int dec = (curr > prev);
    int step = inc - dec;

    sum += (double)base + 0.5 * (double)step;
    base += step;
  }

  return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc_area(const float *restrict map, int start_point, int end_point)
{
    if (end_point <= start_point) {
        return 0;
    }

    const int n = end_point - start_point;
    const float *prevp = map + start_point;
    const float *currp = map + start_point + 1;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid);
    vint32m1_t two_vid = __riscv_vmul_vx_i32m1(vid_i32, 2, vl);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    int processed = 0;
    int vec_end = n - (n % (int)vl);
    while (processed < vec_end) {
        vfloat32m1_t vprev = __riscv_vle32_v_f32m1(prevp + processed, vl);
        vfloat32m1_t vcurr = __riscv_vle32_v_f32m1(currp + processed, vl);

        vbool32_t inc = __riscv_vmflt_vv_f32m1_b32(vcurr, vprev, vl);
        vbool32_t dec = __riscv_vmflt_vv_f32m1_b32(vprev, vcurr, vl);

        vint32m1_t step = __riscv_vmv_v_x_i32m1(0, vl);
        step = __riscv_vadd_vx_i32m1_m(inc, step, 1, vl);
        step = __riscv_vadd_vx_i32m1_m(dec, step, -1, vl);

        int base_w2 = (int)((int64_t)2 * (int64_t)n - 1 - ((int64_t)processed << 1));
        vint32m1_t w2 = __riscv_vrsub_vx_i32m1(two_vid, base_w2, vl);

        vint64m2_t step64 = __riscv_vsext_vf2_i64m2(step, vl);
        vint64m2_t w264 = __riscv_vsext_vf2_i64m2(w2, vl);
        vint64m2_t prod = __riscv_vmul_vv_i64m2(step64, w264, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, prod, vl);
        processed += (int)vl;
    }

    vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t s = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vl);
    long partial[1];
    __riscv_vse64_v_i64m1(partial, s, 1);
    int64_t total2 = (int64_t)partial[0];

    while (processed < n) {
        float prev = prevp[processed];
        float curr = currp[processed];
        int step = (curr < prev) - (curr > prev);
        int idx = start_point + 1 + processed;
        int w = end_point - idx;
        int64_t weight2 = 2LL * (int64_t)w + 1;
        total2 += (int64_t)step * weight2;
        processed++;
    }

    return (int)(total2 / 2);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3166
 * Dataset record id: teacher::codenet_7828869caf8edb9b_simple_seed::grounded_direct_v1
 * sample_id: codenet_7828869caf8edb9b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
long long int day(int y,int m,int d){
  long long int year = 0;
  int *py = &y;
  int *pm = &m;
  for(int i = 0; i < *(py + 0); ++i){
    year += (i % 3) ? 195 : 200;
  }
  int month_index = *(pm + 0) - 1;
  int month_days = (*(py + 0) % 3 == 0) ? 20 : 19;
  return year + (long long int)month_index * month_days + d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long day(int y, int m, int d)
{
    int64_t year = 0;

    if (y > 0) {
        const size_t vlmax = __riscv_vsetvlmax_e64m1();
        vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
        vuint64m1_t vrem = __riscv_vremu_vx_u64m1(vid, 3, vlmax);
        vbool64_t m0 = __riscv_vmseq_vx_u64m1_b64(vrem, 0, vlmax);
        vbool64_t m1 = __riscv_vmseq_vx_u64m1_b64(vrem, 2, vlmax);
        vbool64_t m2 = __riscv_vmseq_vx_u64m1_b64(vrem, 1, vlmax);

        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
        const size_t ysz = (size_t)y;

        size_t i = 0;
        for (; i + vlmax <= ysz; i += vlmax) {
            const int imod = (int)(i % 3u);
            vbool64_t mm = (imod == 0) ? m0 : (imod == 1) ? m1 : m2;

            vint64m1_t v = __riscv_vmv_v_x_i64m1(195, vlmax);
            v = __riscv_vadd_vx_i64m1_m(mm, v, 5, vlmax);
            vacc = __riscv_vadd_vv_i64m1(vacc, v, vlmax);
        }
        if (i < ysz) {
            const size_t vl = __riscv_vsetvl_e64m1(ysz - i);
            const int imod = (int)(i % 3u);
            vbool64_t mm = (imod == 0) ? m0 : (imod == 1) ? m1 : m2;

            vint64m1_t v = __riscv_vmv_v_x_i64m1(195, vl);
            v = __riscv_vadd_vx_i64m1_m(mm, v, 5, vl);
            vacc = __riscv_vadd_vv_i64m1_tu(vacc, vacc, v, vl);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        year = __riscv_vmv_x_s_i64m1_i64(vred);
    }

    int month_index = m - 1;
    int month_days = (y % 3 == 0) ? 20 : 19;
    return (long long)(year + (int64_t)month_index * (int64_t)month_days + (int64_t)d);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4775
 * Dataset record id: teacher::codenet_b9982bfa1b66e0ad_simple_seed::grounded_direct_v1
 * sample_id: codenet_b9982bfa1b66e0ad_simple_seed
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
int solve2(const int *xy, int n){
  int y = 0;
  int ans = n > 0 ? xy[0] : 0;
  while (y < n) {
    int cand = y + xy[y] - y * y;
    ans = cand < ans ? cand : ans;
    y++;
  }
  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve2(const int *xy, int n)
{
    if (n <= 0) {
        return 0;
    }

    const int32_t *xy32 = (const int32_t *)xy;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vxy = __riscv_vle32_v_i32m1(xy32 + i, vl);
        vuint32m1_t voff_u = __riscv_vid_v_u32m1(vl);
        vint32m1_t voff = __riscv_vreinterpret_v_u32m1_i32m1(voff_u);
        vint32m1_t vy = __riscv_vadd_vx_i32m1(voff, (int32_t)i, vl);
        vint32m1_t vy2 = __riscv_vmul_vv_i32m1(vy, vy, vl);

        vint32m1_t vcand = __riscv_vadd_vv_i32m1(vxy, vy, vl);
        vcand = __riscv_vsub_vv_i32m1(vcand, vy2, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, __riscv_vmv_v_x_i32m1(0x7fffffff, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

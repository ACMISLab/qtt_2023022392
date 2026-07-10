/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3732
 * Dataset record id: teacher::codenet_8fb1b819199ff332_simple_seed::grounded_direct_v1
 * sample_id: codenet_8fb1b819199ff332_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int bitCnt(int n, const int *r_ptr) {
    int cnt = 0;
    int r = r_ptr[0];
    while (n > 0) {
        if (n % 2 == 1) cnt++;
        n /= 2;
    }
    if (r - cnt < cnt) {
        return r - cnt;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bitCnt(int n, const int *r_ptr)
{
    int r = r_ptr[0];
    int cnt = 0;

    if (n > 0) {
        uint32_t un = (uint32_t)n;
        size_t vlmax = __riscv_vsetvl_e32m1(32);
        vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

        int k = 0;
        while (k < 32) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(32 - k));
            vuint32m1_t vshift = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)k, vl);
            vuint32m1_t vun = __riscv_vmv_v_x_u32m1(un, vl);
            vuint32m1_t vbit = __riscv_vand_vx_u32m1(__riscv_vsrl_vv_u32m1(vun, vshift, vl), 1u, vl);
            vacc = __riscv_vadd_vv_u32m1(vacc, vbit, vl);
            k += (int)vl;
        }

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
        cnt = (int)__riscv_vmv_x_s_u32m1_u32(vsum);
    }

    int rc = r - cnt;
    return (rc < cnt) ? rc : cnt;
}

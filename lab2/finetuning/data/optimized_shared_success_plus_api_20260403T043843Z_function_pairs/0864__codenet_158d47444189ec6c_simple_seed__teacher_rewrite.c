/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0864
 * Dataset record id: teacher::codenet_158d47444189ec6c_simple_seed::grounded_direct_v1
 * sample_id: codenet_158d47444189ec6c_simple_seed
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
int count_primes_step2(int m, int l, int *flags) {
    int cnt = 0;
    int i = 0;
    while (m + 2 * i <= 2 * l) {
        int a = m + 2 * i;
        int j = 2;
        int is_prime = a >= 2;
        while (is_prime && j <= a / j) {
            if (a % j == 0) {
                is_prime = 0;
            }
            j++;
        }
        flags[i] = is_prime;
        cnt += is_prime;
        i++;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_step2(int m, int l, int *flags)
{
    int64_t two_l = (int64_t)l * 2;
    int64_t mm = (int64_t)m;
    if (mm > two_l) {
        return 0;
    }

    int64_t diff = two_l - mm;
    int n = (int)(diff / 2 + 1);
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    const int parity_even = ((m & 1) == 0);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t two_idx = __riscv_vadd_vv_u32m1(idx, idx, vl);
        vuint32m1_t au = __riscv_vadd_vx_u32m1(two_idx, (uint32_t)m, vl);
        vint32m1_t a = __riscv_vreinterpret_v_u32m1_i32m1(au);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vprime;
        if (parity_even) {
            vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(a, 2, vl);
            vprime = __riscv_vmerge_vxm_i32m1(vzero, 1, eq2, vl);
        } else {
            vbool32_t ge2 = __riscv_vmsge_vx_i32m1_b32(a, 2, vl);
            vprime = __riscv_vmerge_vxm_i32m1(vzero, 1, ge2, vl);

            int max_a = m + 2 * (i + (int)vl - 1);
            if (max_a < 0) max_a = 0;
            int limit = (int)sqrt((double)max_a);

            for (int j = 3; j <= limit; j += 2) {
                int jj = j * j;
                vbool32_t need_m = __riscv_vmsge_vx_i32m1_b32(a, jj, vl);
                vint32m1_t need = __riscv_vmerge_vxm_i32m1(vzero, 1, need_m, vl);

                vint32m1_t rem = __riscv_vrem_vx_i32m1(a, j, vl);
                vbool32_t div0_m = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                vint32m1_t div0 = __riscv_vmerge_vxm_i32m1(vzero, 1, div0_m, vl);

                vint32m1_t comp = __riscv_vmin_vv_i32m1(need, div0, vl);
                vbool32_t alive_m = __riscv_vmseq_vx_i32m1_b32(comp, 0, vl);
                vint32m1_t alive = __riscv_vmerge_vxm_i32m1(vzero, 1, alive_m, vl);
                vprime = __riscv_vmin_vv_i32m1(vprime, alive, vl);
            }
        }

        vint32m1_t vflag = vprime;
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflag, vl);

        vuint32m1_t vflag_u = __riscv_vreinterpret_v_i32m1_u32m1(vflag);
        vacc = __riscv_vadd_vv_u32m1(vacc, vflag_u, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    uint32_t sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_u32m1(&sum, red, vl1);
    return (int)sum;
}

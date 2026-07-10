/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6337
 * Dataset record id: teacher::codenet_583d3c90673d5dc0_simple_seed::skeleton_first_v1
 * sample_id: codenet_583d3c90673d5dc0_simple_seed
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
void update_memo_simple(int n, int *restrict memo) {
    if (!memo[n]) {
        if (n % 2 == 0) {
            memo[n] = 2;
        } else {
            int composite = 0;
            for (int i = 3; i <= n / i; i += 2) {
                composite |= (n % i == 0);
            }
            memo[n] = composite ? 2 : 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_memo_simple(int n, int *restrict memo)
{
    if (memo[n]) return;

    if ((n & 1) == 0) {
        memo[n] = 2;
        return;
    }

    int limit = 0;
    if (n > 0) {
        int x = n;
        int r = 0;
        int bit = 1 << 30;
        while (bit > x) bit >>= 2;
        while (bit) {
            if (x >= r + bit) {
                x -= r + bit;
                r = (r >> 1) + bit;
            } else {
                r >>= 1;
            }
            bit >>= 2;
        }
        limit = r;
        while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)n) ++limit;
        while ((long long)limit * (long long)limit > (long long)n) --limit;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t step_v = __riscv_vmul_vx_u32m1(vid, 2u, vlmax);
    vuint32m1_t n_v = __riscv_vmv_v_x_u32m1((uint32_t)n, vlmax);
    vuint32m1_t hits_v = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int d = 3;
    const int step = (int)(2 * (int)vlmax);
    while (d <= limit) {
        int cnt = ((limit - d) / 2) + 1;
        if (cnt > (int)vlmax) cnt = (int)vlmax;

        vbool32_t active_m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)cnt, vlmax);
        vuint32m1_t div_v = __riscv_vadd_vx_u32m1(step_v, (uint32_t)d, vlmax);
        vuint32m1_t div_sel_v = __riscv_vmerge_vxm_u32m1(div_v, (uint32_t)n + 1u, active_m, vlmax);
        vuint32m1_t rem_v = __riscv_vremu_vv_u32m1(n_v, div_sel_v, vlmax);
        vbool32_t hit_m = __riscv_vmseq_vx_u32m1_b32(rem_v, 0u, vlmax);
        hits_v = __riscv_vadd_vx_u32m1_m(hit_m, hits_v, 1u, vlmax);

        d += step;
    }

    vuint32m1_t red0_v = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t sum_v = __riscv_vredsum_vs_u32m1_u32m1(hits_v, red0_v, vlmax);
    uint32_t composite = __riscv_vmv_x_s_u32m1_u32(sum_v) != 0u;

    memo[n] = composite ? 2 : 1;
}

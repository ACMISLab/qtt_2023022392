/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7307
 * Dataset record id: teacher::codenet_c47e3b1f70a0d2f5_simple_seed::grounded_direct_v1
 * sample_id: codenet_c47e3b1f70a0d2f5_simple_seed
 * split: test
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
int simple_seed(const int *restrict d, int l, int cmax[restrict static 10]) {
    int b = 0;
    for (int i = l - 1; i >= 0; --i) {
        int pick = -1;
        for (int j = 9; j >= 0; --j) {
            pick = (pick < 0 && cmax[j] > 0) ? j : pick;
        }
        int has_pick = (pick >= 0);
        int idx = has_pick ? pick : 0;
        b += has_pick ? (idx * d[i]) : 0;
        cmax[idx] -= has_pick;
    }
    return b;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict d, int l, int cmax[restrict static 10])
{
    int b = 0;
    if (l <= 0) return 0;

    const int32_t *d32 = (const int32_t *)d;

    int pick = -1;
    for (int j = 9; j >= 0; --j) {
        if (cmax[j] > 0) {
            pick = j;
            break;
        }
    }

    int i = l - 1;
    while (i >= 0 && pick >= 0) {
        int avail = cmax[pick];
        if (avail <= 0) {
            int next = -1;
            for (int j = pick - 1; j >= 0; --j) {
                if (cmax[j] > 0) {
                    next = j;
                    break;
                }
            }
            pick = next;
            continue;
        }

        int seg = avail;
        if (seg > i + 1) seg = i + 1;

        int start = i - seg + 1;
        int off = start;
        int n = seg;

        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        while (n >= (int)vl) {
            vint32m1_t vd = __riscv_vle32_v_i32m1(d32 + off, vl);
            vint32m1_t vm = __riscv_vmul_vx_i32m1(vd, (int32_t)pick, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vm, vl);

            off += (int)vl;
            n -= (int)vl;
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vl), vl);
        b += (int)__riscv_vmv_x_s_i32m1_i32(vsum);

        for (int t = 0; t < n; ++t) b += pick * d32[off + t];

        cmax[pick] -= seg;
        i -= seg;

        if (i >= 0 && cmax[pick] <= 0) {
            int next = -1;
            for (int j = pick - 1; j >= 0; --j) {
                if (cmax[j] > 0) {
                    next = j;
                    break;
                }
            }
            pick = next;
        }
    }

    return b;
}

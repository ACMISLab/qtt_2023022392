/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3124
 * Dataset record id: teacher::codenet_75f3726a7b399efa_variant_a::grounded_direct_v1
 * sample_id: codenet_75f3726a7b399efa_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int max_except_index(const int *A, int N, int i) {
    int k;
    int found = 0;
    int mn = 0;
    for (k = 0; k < N; k++) {
        if (k == i) {
            continue;
        }
        if (!found || mn < *(A + k)) {
            mn = *(A + k);
            found = 1;
        }
    }
    return mn;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_except_index(const int *A, int N, int i)
{
    if (N <= 0) {
        return 0;
    }
    if (N == 1 && i == 0) {
        return 0;
    }

    const int32_t neg_inf = (int32_t)(-2147483647 - 1);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)N);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);

    int base = 0;
    for (; base + (int)vlmax <= N; base += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(A + base, vlmax);

        int skip = i - base;
        if ((unsigned)skip < (unsigned)vlmax) {
            vbool32_t mskip = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)skip, vlmax);
            v = __riscv_vmerge_vxm_i32m1(v, neg_inf, mskip, vlmax);
        }

        vbest = __riscv_vmax_vv_i32m1(vbest, v, vlmax);
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(neg_inf, vlmax);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vbest, init, vlmax);

    int32_t out;
    __riscv_vse32_v_i32m1(&out, red, 1);

    int mn = (int)out;
    for (int k = base; k < N; ++k) {
        if (k == i) {
            continue;
        }
        int val = A[k];
        if (mn < val) {
            mn = val;
        }
    }

    return mn;
}

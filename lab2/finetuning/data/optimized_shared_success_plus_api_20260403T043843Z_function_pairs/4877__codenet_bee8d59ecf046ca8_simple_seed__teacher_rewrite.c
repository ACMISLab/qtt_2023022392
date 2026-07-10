/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4877
 * Dataset record id: teacher::codenet_bee8d59ecf046ca8_simple_seed::grounded_direct_v1
 * sample_id: codenet_bee8d59ecf046ca8_simple_seed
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
void rotate_tail_block(int *deck, int n, int p, int c) {
    if (deck == 0 || n <= 0 || p <= 1 || c <= 0 || p + c - 1 > n) {
        return;
    }

    for (int l = n - p - c + 1, r = n - p; l < r; ++l, --r) {
        int t = deck[l];
        deck[l] = deck[r];
        deck[r] = t;
    }
    for (int l = n - p + 1, r = n - 1; l < r; ++l, --r) {
        int t = deck[l];
        deck[l] = deck[r];
        deck[r] = t;
    }
    for (int l = n - p - c + 1, r = n - 1; l < r; ++l, --r) {
        int t = deck[l];
        deck[l] = deck[r];
        deck[r] = t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_tail_block(int *deck, int n, int p, int c)
{
    if (deck == 0 || n <= 0 || p <= 1 || c <= 0 || p + c - 1 > n) {
        return;
    }

    int32_t *d32 = (int32_t *)deck;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int vlmax_i = (int)vlmax;

    vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vrev = __riscv_vsub_vv_u32m1(__riscv_vmv_v_x_u32m1((uint32_t)(vlmax - 1), vlmax), vidx, vlmax);

    {
        int l = n - p - c + 1;
        int r = n - p;
        while (l + vlmax_i - 1 < r - vlmax_i + 1) {
            vint32m1_t vlv = __riscv_vle32_v_i32m1((const int32_t *)(d32 + l), vlmax);
            vint32m1_t vrv = __riscv_vle32_v_i32m1((const int32_t *)(d32 + (r - vlmax_i + 1)), vlmax);
            vint32m1_t vlv_rev = __riscv_vrgather_vv_i32m1(vlv, vrev, vlmax);
            vint32m1_t vrv_rev = __riscv_vrgather_vv_i32m1(vrv, vrev, vlmax);
            __riscv_vse32_v_i32m1(d32 + l, vrv_rev, vlmax);
            __riscv_vse32_v_i32m1(d32 + (r - vlmax_i + 1), vlv_rev, vlmax);
            l += vlmax_i;
            r -= vlmax_i;
        }
        while (l < r) {
            int32_t t = d32[l];
            d32[l] = d32[r];
            d32[r] = t;
            ++l;
            --r;
        }
    }

    {
        int l = n - p + 1;
        int r = n - 1;
        while (l + vlmax_i - 1 < r - vlmax_i + 1) {
            vint32m1_t vlv = __riscv_vle32_v_i32m1((const int32_t *)(d32 + l), vlmax);
            vint32m1_t vrv = __riscv_vle32_v_i32m1((const int32_t *)(d32 + (r - vlmax_i + 1)), vlmax);
            vint32m1_t vlv_rev = __riscv_vrgather_vv_i32m1(vlv, vrev, vlmax);
            vint32m1_t vrv_rev = __riscv_vrgather_vv_i32m1(vrv, vrev, vlmax);
            __riscv_vse32_v_i32m1(d32 + l, vrv_rev, vlmax);
            __riscv_vse32_v_i32m1(d32 + (r - vlmax_i + 1), vlv_rev, vlmax);
            l += vlmax_i;
            r -= vlmax_i;
        }
        while (l < r) {
            int32_t t = d32[l];
            d32[l] = d32[r];
            d32[r] = t;
            ++l;
            --r;
        }
    }

    {
        int l = n - p - c + 1;
        int r = n - 1;
        while (l + vlmax_i - 1 < r - vlmax_i + 1) {
            vint32m1_t vlv = __riscv_vle32_v_i32m1((const int32_t *)(d32 + l), vlmax);
            vint32m1_t vrv = __riscv_vle32_v_i32m1((const int32_t *)(d32 + (r - vlmax_i + 1)), vlmax);
            vint32m1_t vlv_rev = __riscv_vrgather_vv_i32m1(vlv, vrev, vlmax);
            vint32m1_t vrv_rev = __riscv_vrgather_vv_i32m1(vrv, vrev, vlmax);
            __riscv_vse32_v_i32m1(d32 + l, vrv_rev, vlmax);
            __riscv_vse32_v_i32m1(d32 + (r - vlmax_i + 1), vlv_rev, vlmax);
            l += vlmax_i;
            r -= vlmax_i;
        }
        while (l < r) {
            int32_t t = d32[l];
            d32[l] = d32[r];
            d32[r] = t;
            ++l;
            --r;
        }
    }
}

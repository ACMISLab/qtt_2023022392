/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0252
 * Dataset record id: seed_271_codenet_snippet_91427ca773b25ed3
 * sample_id: seed_271_codenet_snippet_91427ca773b25ed3
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
int seed_fn_271_codenet_snip(int n, int r, int p, int *restrict C, const _Float16 *restrict in)
{
    C[0] = 1 % p;
    for (int j = 1; j <= r; ++j) {
        C[j] = 0;
    }
    for (int i = 1; i <= n; ++i) {
        int upper = i < r ? i : r;
        float x = (float)in[i - 1];
        int keep = ((int)(x >= 0.0f ? x : -x)) % p;
        for (int j = upper; j > 0; --j) {
            C[j] = (C[j] + C[j - 1] + keep) % p;
        }
    }
    return C[r];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>

int seed_fn_271_codenet_snip(int n, int r, int p, int *restrict C, const _Float16 *restrict in)
{
    C[0] = 1 % p;
    for (int j = 1; j <= r; ++j) {
        C[j] = 0;
    }
    for (int i = 1; i <= n; ++i) {
        int upper = i < r ? i : r;
        float x = (float)in[i - 1];
        int keep = ((int)(x >= 0.0f ? x : -x)) % p;

        int j = upper;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)j);
            int start = j - (int)vl + 1;
            vint32m1_t vcur = __riscv_vle32_v_i32m1(&C[start], vl);
            vint32m1_t vprev = __riscv_vle32_v_i32m1(&C[start - 1], vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
            vsum = __riscv_vadd_vx_i32m1(vsum, keep, vl);
            vsum = __riscv_vrem_vx_i32m1(vsum, p, vl);
            __riscv_vse32_v_i32m1(&C[start], vsum, vl);
            j = start - 1;
        }
    }
    return C[r];
}

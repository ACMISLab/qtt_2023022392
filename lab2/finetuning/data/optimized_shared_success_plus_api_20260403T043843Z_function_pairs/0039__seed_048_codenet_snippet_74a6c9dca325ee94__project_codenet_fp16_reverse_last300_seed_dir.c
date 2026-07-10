/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0039
 * Dataset record id: seed_048_codenet_snippet_74a6c9dca325ee94
 * sample_id: seed_048_codenet_snippet_74a6c9dca325ee94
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
int seed_fn_048_codenet_snip(
    int N,
    int *restrict vi,
    const int *restrict ti,
    const _Float16 *restrict slack
) {
    for (int i = N - 1; i >= 0; i--) {
        float s = (float)slack[i];
        int cand = vi[i + 1] + ti[i] + (int)(0.5f * s);
        if (vi[i] > cand) {
            vi[i] = cand;
        }
    }
    for (int i = 0; i < N; i++) {
        float s = (float)slack[i + 1];
        int cand = vi[i] + ti[i + 1] + (int)(0.5f * s);
        if (vi[i + 1] > cand) {
            vi[i + 1] = cand;
        }
    }
    int v = 0;
    for (int i = 0; i <= N; i++) {
        if (vi[i] > v) {
            v = vi[i];
        }
    }
    return v;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_048_codenet_snip(
    int N,
    int *restrict vi,
    const int *restrict ti,
    const _Float16 *restrict slack
) {
    for (int i = N - 1; i >= 0; i--) {
        float s = (float)slack[i];
        int cand = vi[i + 1] + ti[i] + (int)(0.5f * s);
        if (vi[i] > cand) {
            vi[i] = cand;
        }
    }
    for (int i = 0; i < N; i++) {
        float s = (float)slack[i + 1];
        int cand = vi[i] + ti[i + 1] + (int)(0.5f * s);
        if (vi[i + 1] > cand) {
            vi[i + 1] = cand;
        }
    }

    int count = N + 1;
    if (count <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vvi = __riscv_vle32_v_i32m1(&vi[i], vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vvi, vl);
        i += (int)vl;
    }

    vint32m1_t vred =
        __riscv_vredmax_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}

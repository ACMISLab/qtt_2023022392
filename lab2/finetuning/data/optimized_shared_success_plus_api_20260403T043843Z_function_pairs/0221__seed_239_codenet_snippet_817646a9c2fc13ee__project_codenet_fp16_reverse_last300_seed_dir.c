/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0221
 * Dataset record id: seed_239_codenet_snippet_817646a9c2fc13ee
 * sample_id: seed_239_codenet_snippet_817646a9c2fc13ee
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
float seed_fn_239_codenet_snip(const _Float16 *restrict L, const int *restrict visited, int n, int i, float sum) {
    int all_visited = 1;
    for (int k = 0; k < n; ++k) {
        if (!visited[k]) {
            all_visited = 0;
        }
    }
    float total = 0.0f;
    if (all_visited) {
        total += sum;
    } else {
        for (int j = 0; j < n; ++j) {
            if (!visited[j]) {
                float w = (float)L[i * n + j];
                total += sum + w;
            }
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_239_codenet_snip(const _Float16 *restrict L, const int *restrict visited, int n, int i, float sum) {
    int all_visited = 1;
    for (int k = 0; k < n; ++k) {
        if (!visited[k]) {
            all_visited = 0;
        }
    }

    if (all_visited) {
        return sum;
    }

    const _Float16 *row = L + (size_t)i * (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int j = 0; j < n;) {
        size_t vl16 = __riscv_vsetvl_e16mf2((size_t)(n - j));
        vfloat16mf2_t w16 = __riscv_vle16_v_f16mf2(row + j, vl16);
        vfloat32m1_t w32 = __riscv_vfwcvt_f_f_v_f32m1(w16, vl16);
        vfloat32m1_t val = __riscv_vfadd_vf_f32m1(w32, sum, vl16);

        size_t vl = __riscv_vsetvl_e32m1(vl16);
        vint32m1_t vvis = __riscv_vle32_v_i32m1(visited + j, vl);
        vbool32_t unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        vfloat32m1_t contrib = __riscv_vmerge_vvm_f32m1(__riscv_vfmv_v_f_f32m1(0.0f, vl), val, unvis, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, contrib, vl);

        j += (int)vl;
    }

    vfloat32m1_t red = __riscv_vfredosum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0898
 * Dataset record id: teacher::codenet_196316e3f1a985a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_196316e3f1a985a8_simple_seed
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
void simple_seed(const int *restrict tetrahedral, int tetrahedral_len, int n, int *restrict out_min_depth, int *restrict out_min_odd_depth)
{
    const int INF = 0x3f3f3f3f;
    int min_depth = INF;
    int min_odd_depth = INF;
    int pos = 0;

    if (tetrahedral_len <= 0) {
        *out_min_depth = min_depth;
        *out_min_odd_depth = min_odd_depth;
        return;
    }

    while (pos < tetrahedral_len && tetrahedral[pos] < n)
    {
        ++pos;
    }
    pos = (pos < tetrahedral_len) ? pos : (tetrahedral_len - 1);

    for (int i = pos; i >= 0; --i)
    {
        int v = tetrahedral[i];
        min_depth = (v < min_depth) ? v : min_depth;
        int odd_v = (v & 1) ? v : INF;
        min_odd_depth = (odd_v < min_odd_depth) ? odd_v : min_odd_depth;
    }

    *out_min_depth = min_depth;
    *out_min_odd_depth = min_odd_depth;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *restrict tetrahedral, int tetrahedral_len, int n, int *restrict out_min_depth, int *restrict out_min_odd_depth)
{
    const int32_t INF = (int32_t)0x3f3f3f3f;
    int32_t min_depth = INF;
    int32_t min_odd_depth = INF;
    int pos = 0;

    if (tetrahedral_len <= 0) {
        *out_min_depth = (int)min_depth;
        *out_min_odd_depth = (int)min_odd_depth;
        return;
    }

    while (pos < tetrahedral_len && tetrahedral[pos] < n) {
        ++pos;
    }
    pos = (pos < tetrahedral_len) ? pos : (tetrahedral_len - 1);

    const int len = pos + 1;
    if (len > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t vmin = __riscv_vmv_v_x_i32m1(INF, vlmax);
        vint32m1_t vmin_odd = __riscv_vmv_v_x_i32m1(INF, vlmax);

        for (int i = 0; i < len; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tetrahedral + i), vl);

            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);

            const vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
            const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
            const vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
            const vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vinf, v, modd, vl);
            vmin_odd = __riscv_vmin_vv_i32m1(vmin_odd, vodd, vl);

            i += (int)vl;
        }

        const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INF, vlmax);
        const vint32m1_t vred_min = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
        const vint32m1_t vred_odd = __riscv_vredmin_vs_i32m1_i32m1(vmin_odd, vinit, vlmax);
        __riscv_vse32_v_i32m1(&min_depth, vred_min, 1);
        __riscv_vse32_v_i32m1(&min_odd_depth, vred_odd, 1);
    }

    *out_min_depth = (int)min_depth;
    *out_min_odd_depth = (int)min_odd_depth;
}

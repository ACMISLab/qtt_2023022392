/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5978
 * Dataset record id: teacher::codenet_0d66cad75551718c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0d66cad75551718c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int dfs(unsigned char *t, int h, int w, unsigned char target){
    int n = h * w;
    int changed = 0;
    for(int i = 0; i < n; ++i){
        unsigned char v = t[i];
        unsigned char hit = (unsigned char)(v == target);
        t[i] = hit ? 0u : v;
        changed += (int)hit;
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(unsigned char *t, int h, int w, unsigned char target)
{
    int n = h * w;
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
    vuint32m4_t acc = __riscv_vmv_v_x_u32m4(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t v = __riscv_vle8_v_u8m1(t + i, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);

        vuint8m1_t v_new = __riscv_vmerge_vxm_u8m1(v, 0u, m, vl);
        __riscv_vse8_v_u8m1(t + i, v_new, vl);

        vuint8m1_t zeros8 = __riscv_vmv_v_x_u8m1(0u, vl);
        vuint8m1_t hits8 = __riscv_vmerge_vxm_u8m1(zeros8, 1u, m, vl);
        vuint16m2_t hits16 = __riscv_vwaddu_vx_u16m2(hits8, 0u, vl);
        vuint32m4_t hits32 = __riscv_vwaddu_vx_u32m4(hits16, 0u, vl);
        acc = __riscv_vadd_vv_u32m4(acc, hits32, vl);

        i += (int)vl;
    }

    vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t sum = __riscv_vredsum_vs_u32m4_u32m1(acc, zero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(sum);
}

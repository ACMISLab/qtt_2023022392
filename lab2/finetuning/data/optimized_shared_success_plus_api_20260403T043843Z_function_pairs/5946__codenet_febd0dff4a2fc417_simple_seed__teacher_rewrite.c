/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5946
 * Dataset record id: teacher::codenet_febd0dff4a2fc417_simple_seed::grounded_direct_v1
 * sample_id: codenet_febd0dff4a2fc417_simple_seed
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
int extract_brackets(const char *restrict str, int n, char *restrict res)
{
    int w = 0;
    for (int i = 0; i < n; ++i) {
        char c = str[i];
        unsigned keep = (c == '(') | (c == ')') | (c == '[') | (c == ']') | (c == '{') | (c == '}');
        res[w] = c;
        w += (int)keep;
    }
    res[w] = '\0';
    return w;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_brackets(const char *restrict str, int n, char *restrict res)
{
    if (n <= 0) {
        res[0] = '\0';
        return 0;
    }

    const uint8_t *src = (const uint8_t *)str;
    uint8_t *dst = (uint8_t *)res;

    int w = 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1(src + i, vl);

        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'(', vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)')', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'[', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)']', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'{', vl), vl);
        m = __riscv_vmor_mm_b8(m, __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'}', vl), vl);

        size_t keep = __riscv_vcpop_m_b8(m, vl);
        if (keep != 0) {
            vuint8m1_t vc = __riscv_vcompress_vm_u8m1(v, m, vl);
            __riscv_vse8_v_u8m1(dst + w, vc, keep);
            w += (int)keep;
        }
        i += (int)vl;
    }

    res[w] = '\0';
    return w;
}

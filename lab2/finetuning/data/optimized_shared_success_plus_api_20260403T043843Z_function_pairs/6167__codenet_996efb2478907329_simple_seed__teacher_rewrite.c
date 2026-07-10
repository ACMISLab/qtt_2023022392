/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6167
 * Dataset record id: teacher::codenet_996efb2478907329_simple_seed::whitelist_strict_v1
 * sample_id: codenet_996efb2478907329_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int setup(const char *s, int n, char *ns) {
    int k = 0;
    for (int i = 0; i < n; ++i) {
        char c = s[i];
        int keep = (c == '(') || (c == ')') || (c == '[') || (c == ']');
        ns[k] = c;
        k += keep;
    }
    ns[k] = '\0';
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int setup(const char *s, int n, char *ns)
{
    int k = 0;
    if (n <= 0) {
        ns[0] = '\0';
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);

        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'(', vl);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)')', vl);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'[', vl);
        vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)']', vl);

        vbool8_t m = __riscv_vmor_mm_b8(m0, m1, vl);
        m = __riscv_vmor_mm_b8(m, m2, vl);
        m = __riscv_vmor_mm_b8(m, m3, vl);

        vuint8m1_t vc = __riscv_vcompress_vm_u8m1(v, m, vl);
        size_t cnt = __riscv_vcpop_m_b8(m, vl);

        if (cnt != 0) {
            size_t vl_out = __riscv_vsetvl_e8m1(cnt);
            __riscv_vse8_v_u8m1((uint8_t *)(ns + k), vc, vl_out);
            k += (int)cnt;
        }

        i += (int)vl;
    }

    ns[k] = '\0';
    return k;
}

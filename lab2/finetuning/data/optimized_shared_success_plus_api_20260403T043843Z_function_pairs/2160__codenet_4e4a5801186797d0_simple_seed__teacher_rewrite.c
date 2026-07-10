/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2160
 * Dataset record id: teacher::codenet_4e4a5801186797d0_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e4a5801186797d0_simple_seed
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
int build_code(const char *a, const char *c, int *m, int n) {
    int x = 0;
    for (int i = 0; i < n; ++i) {
        int found = 0;
        for (int j = 0; a[j] != '\0'; ++j) {
            if (a[j] == c[i]) {
                found = 1;
                break;
            }
        }
        if (found && m[i] == 0) {
            m[i] = 1;
        }
        x = x * 10 + m[i];
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_code(const char *a, const char *c, int *m, int n)
{
    unsigned char present[256] = {0};
    for (const unsigned char *p = (const unsigned char *)a; *p != 0; ++p) {
        present[*p] = 1;
    }

    int i = 0;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vm, 0, vl);

        __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vc = __riscv_vle8_v_u8mf4((const uint8_t *)(c + i), vl);
        vuint8mf4_t vf = __riscv_vluxei8_v_u8mf4((const uint8_t *)present, vc, vl);
        vbool32_t m_found = __riscv_vmsne_vx_u8mf4_b32(vf, 0, vl);

        __riscv_vsetvl_e32m1(vl);
        vbool32_t m_set = __riscv_vmand_mm_b32(m_found, m_zero, vl);
        vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(vm, 1, m_set, vl);
        __riscv_vse32_v_i32m1((int32_t *)(m + i), vnew, vl);

        i += (int)vl;
    }

    int x = 0;
    for (int t = 0; t < n; ++t) {
        x = x * 10 + m[t];
    }
    return x;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5550
 * Dataset record id: teacher::codenet_dd325e737ddc0fbd_simple_seed::grounded_direct_v1
 * sample_id: codenet_dd325e737ddc0fbd_simple_seed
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
int build_code_simple(const char *a, const char *c, int *m, int n) {
    int x = 0;
    int factor = 1;
    for (int i = n - 1; i >= 0; --i) {
        int present = 0;
        for (int j = 0; a[j] != '\0'; ++j) {
            if (a[j] == c[i]) {
                present = 1;
                break;
            }
        }
        if (present && m[i] == 0) {
            m[i] = 1;
        }
        x += m[i] * factor;
        factor *= 10;
    }
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_code_simple(const char *a, const char *c, int *m, int n)
{
    int32_t present_table[256];
    for (int k = 0; k < 256; ++k) present_table[k] = 0;

    for (int j = 0; a[j] != '\0'; ++j) {
        present_table[(unsigned char)a[j]] = 1;
    }

    if (n <= 0) return 0;

    int32_t pow10[n];
    int32_t factor = 1;
    for (int i = n - 1; i >= 0; --i) {
        pow10[i] = factor;
        factor *= 10;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(m + i), vl);
        const vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(pow10 + i), vl);

        const vuint8mf4_t vc8 = __riscv_vle8_v_u8mf4((const uint8_t *)(c + i), vl);
        const vuint32m1_t vc32 = __riscv_vzext_vf4_u32m1(vc8, vl);
        const vuint32m1_t idx_bytes = __riscv_vsll_vx_u32m1(vc32, 2, vl);
        const vint32m1_t vpres =
            __riscv_vloxei32_v_i32m1((const int32_t *)present_table, idx_bytes, vl);

        const vbool32_t mpresent = __riscv_vmsne_vx_i32m1_b32(vpres, 0, vl);
        const vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vm, 0, vl);
        const vbool32_t mupd = __riscv_vmand_mm_b32(mpresent, mzero, vl);

        vm = __riscv_vmerge_vxm_i32m1(vm, 1, mupd, vl);
        __riscv_vse32_v_i32m1((int32_t *)(m + i), vm, vl);

        const vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vm, vw, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

        i += (int)vl;
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(red);
}

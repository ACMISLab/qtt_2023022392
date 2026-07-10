/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7189
 * Dataset record id: teacher::codenet_a1ce395a9f9462d6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a1ce395a9f9462d6_simple_seed
 * split: val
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
void compute_n2_values(const int *y, int *n2, int n, int m, int d) {
    int base = (m - 1) * 20 + d;
    int even_count = (m - 1) / 2;
    int alt = base - even_count;
    for (int i = 0; i < n; ++i) {
        int is_div3 = (y[i] % 3 == 0);
        n2[i] = is_div3 * base + (1 - is_div3) * alt;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_n2_values(const int *y, int *n2, int n, int m, int d)
{
    int base = (m - 1) * 20 + d;
    int even_count = (m - 1) / 2;
    int alt = base - even_count;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t mdiv3 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        vint32m1_t valt = __riscv_vmv_v_x_i32m1(alt, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(valt, base, mdiv3, vl);

        __riscv_vse32_v_i32m1((int32_t *)(n2 + i), vout, vl);
        i += (int)vl;
    }
}

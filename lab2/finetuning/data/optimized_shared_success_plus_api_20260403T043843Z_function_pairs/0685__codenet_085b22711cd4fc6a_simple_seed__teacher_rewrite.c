/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0685
 * Dataset record id: teacher::codenet_085b22711cd4fc6a_simple_seed::grounded_direct_v1
 * sample_id: codenet_085b22711cd4fc6a_simple_seed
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
void build_h_triangle4(const int *restrict ban_row, int *restrict h) {
    for (int j = 0; j < 4; ++j) {
        h[j] = (ban_row[j] != 0) && (ban_row[j] == ban_row[j + 1]);
    }
    for (int j = 1; j < 4; ++j) {
        const int prev = (j - 1) * 4;
        const int cur = j * 4;
        for (int k = 0; k < 4 - j; ++k) {
            h[cur + k] = h[prev + k] && (h[prev + k] == h[prev + k + 1]);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_h_triangle4(const int *restrict ban_row, int *restrict h)
{
    const int32_t *br = (const int32_t *)ban_row;
    int32_t *hh = (int32_t *)h;

    int i = 0;
    while (i < 4) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - i));
        vint32m1_t v0 = __riscv_vle32_v_i32m1(br + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(br + i + 1, vl);
        vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
        vbool32_t m = __riscv_vmand_mm_b32(meq, mnz, vl);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(z, 1, m, vl);
        __riscv_vse32_v_i32m1(hh + i, out, vl);
        i += (int)vl;
    }

    for (int j = 1; j < 4; ++j) {
        const int prev = (j - 1) * 4;
        const int cur = j * 4;
        const int n = 4 - j;

        int k = 0;
        while (k < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            vint32m1_t a = __riscv_vle32_v_i32m1(hh + prev + k, vl);
            vint32m1_t b = __riscv_vle32_v_i32m1(hh + prev + k + 1, vl);
            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(a, b, vl);
            vbool32_t ma = __riscv_vmsne_vx_i32m1_b32(a, 0, vl);
            vbool32_t m = __riscv_vmand_mm_b32(meq, ma, vl);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t out = __riscv_vmerge_vxm_i32m1(z, 1, m, vl);
            __riscv_vse32_v_i32m1(hh + cur + k, out, vl);
            k += (int)vl;
        }
    }
}

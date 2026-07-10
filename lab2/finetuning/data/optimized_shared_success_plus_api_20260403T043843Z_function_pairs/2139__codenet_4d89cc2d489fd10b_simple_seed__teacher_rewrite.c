/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2139
 * Dataset record id: teacher::codenet_4d89cc2d489fd10b_simple_seed::grounded_direct_v1
 * sample_id: codenet_4d89cc2d489fd10b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed_center_run(const int (*restrict a)[5], int n)
{
    int update = 0;
    for (int i = 0; i < n; ++i) {
        int l = 2;
        int r = 2;
        const int center = a[i][2];

        while (l > 0 && a[i][l - 1] == center) {
            --l;
        }
        while (r < 4 && a[i][r + 1] == center) {
            ++r;
        }

        update |= ((r - l + 1) >= 3);
    }
    return update;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_center_run(const int (*restrict a)[5], int n)
{
    const int32_t *base = (const int32_t *)a;
    const ptrdiff_t stride_bytes = (ptrdiff_t)(5 * (int)sizeof(int32_t));

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *p = base + i * 5;

        vint32m1_t v0 = __riscv_vlse32_v_i32m1(p + 0, stride_bytes, vl);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1(p + 1, stride_bytes, vl);
        vint32m1_t v2 = __riscv_vlse32_v_i32m1(p + 2, stride_bytes, vl);
        vint32m1_t v3 = __riscv_vlse32_v_i32m1(p + 3, stride_bytes, vl);
        vint32m1_t v4 = __riscv_vlse32_v_i32m1(p + 4, stride_bytes, vl);

        vbool32_t e0 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
        vbool32_t e1 = __riscv_vmseq_vv_i32m1_b32(v1, v2, vl);
        vbool32_t e3 = __riscv_vmseq_vv_i32m1_b32(v3, v2, vl);
        vbool32_t e4 = __riscv_vmseq_vv_i32m1_b32(v4, v2, vl);

        vbool32_t m10 = __riscv_vmand_mm_b32(e1, e0, vl);
        vbool32_t m13 = __riscv_vmand_mm_b32(e1, e3, vl);
        vbool32_t m34 = __riscv_vmand_mm_b32(e3, e4, vl);
        vbool32_t hit = __riscv_vmor_mm_b32(__riscv_vmor_mm_b32(m10, m13, vl), m34, vl);

        if (__riscv_vcpop_m_b32(hit, vl) != 0) {
            return 1;
        }

        i += (int)vl;
    }

    return 0;
}

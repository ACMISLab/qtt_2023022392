/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0858
 * Dataset record id: teacher::codenet_149a2b0ab1149571_simple_seed::grounded_direct_v1
 * sample_id: codenet_149a2b0ab1149571_simple_seed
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
int count_nonzero_majority_columns(const int *data, int r, int c) {
    int kept = 0;
    for (int i = 0; i < c; i++) {
        int cnt = 0;
        for (int j = 0; j < r; j++) {
            if (data[j * c + i] == 0) cnt++;
        }
        if (cnt >= r / 2) continue;
        else {
            kept++;
        }
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_nonzero_majority_columns(const int *data, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)(const void *)data;
    int thr = r / 2;
    int kept = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *rowp = base + (ptrdiff_t)j * (ptrdiff_t)c + i;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(mz, vcnt, vone, vl);
        }

        vbool32_t mkeep = __riscv_vmslt_vx_i32m1_b32(vcnt, thr, vl);
        vint32m1_t vkeep = __riscv_vmv_v_x_i32m1(0, vl);
        vkeep = __riscv_vadd_vv_i32m1_m(mkeep, vkeep, vone, vl);

        vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vkeep, vzero, vl);
        int32_t cnt = 0;
        __riscv_vse32_v_i32m1(&cnt, vres, 1);
        kept += (int)cnt;

        i += (int)vl;
    }

    return kept;
}

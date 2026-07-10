/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4814
 * Dataset record id: teacher::codenet_bb94bd308ac43915_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb94bd308ac43915_simple_seed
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
int simple_seed_score(const int *keel, const int *senbei, int r, int c) {
    int ma = 0;
    for (int i = 0; i < c; i++) {
        int a = 0;
        for (int j = 0; j < r; j++) {
            int v = senbei[j * c + i];
            if (keel[j] == 1) v = 1 - v;
            a += v;
        }
        ma += ((r - a) > a) ? (r - a) : a;
    }
    return ma;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const int *keel, const int *senbei, int r, int c)
{
    int ma = 0;

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        for (int j = 0; j < r; j++) {
            const int32_t *row = (const int32_t *)(senbei + (size_t)j * (size_t)c + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);

            if (keel[j] == 1) {
                v = __riscv_vsub_vv_i32m1(vone, v, vl);
            }

            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vra = __riscv_vsub_vv_i32m1(vr, vsum, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vra, vl);
        vint32m1_t vma = __riscv_vredsum_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(0, vl), vl);
        ma += (int)__riscv_vmv_x_s_i32m1_i32(vma);

        i += (int)vl;
    }

    return ma;
}

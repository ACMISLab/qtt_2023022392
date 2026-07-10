/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4281
 * Dataset record id: teacher::codenet_a45fec8163e2289d_simple_seed::grounded_direct_v1
 * sample_id: codenet_a45fec8163e2289d_simple_seed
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
void douteki(int *T, const int *C, int MAX) {
    for (int j = 0; j <= MAX; j++) T[j] = 10000;
    T[0] = 0;
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j + C[i] <= MAX; j++) {
            int v = T[j] + 1;
            if (v < T[j + C[i]]) T[j + C[i]] = v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void douteki(int *T, const int *C, int MAX)
{
    if (MAX >= 0) {
        for (int j = 0; j <= MAX; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(MAX - j + 1));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(10000, vl);
            __riscv_vse32_v_i32m1((int32_t *)(T + j), vfill, vl);
            j += (int)vl;
        }
    }

    T[0] = 0;

    for (int i = 0; i < 6; i++) {
        int c = C[i];

        if (c <= 0) {
            continue;
        }

        int limit = MAX - c;
        if (limit < 0)
            continue;

        for (int j = 0; j <= limit; ) {
            size_t avl = (size_t)(limit - j + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            if (vl > (size_t)c)
                vl = (size_t)c;
            vl = __riscv_vsetvl_e32m1(vl);

            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(T + j), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vsrc, 1, vl);
            vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(T + j + c), vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vdst, vcand, vl);
            __riscv_vse32_v_i32m1((int32_t *)(T + j + c), vmin, vl);

            j += (int)vl;
        }
    }
}

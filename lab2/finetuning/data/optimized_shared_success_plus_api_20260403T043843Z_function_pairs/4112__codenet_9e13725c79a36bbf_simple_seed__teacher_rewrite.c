/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4112
 * Dataset record id: teacher::codenet_9e13725c79a36bbf_simple_seed::grounded_direct_v1
 * sample_id: codenet_9e13725c79a36bbf_simple_seed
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
int simple_seed(int R, int C, const int *uR, int *kei) {
    int me = 0;
    int total = 1 << R;
    for (int i = 0; i < total; i++) {
        me = 0;
        for (int j = 0; j < C; j++) {
            kei[j] = uR[j];
        }
        for (int j = 0; j < R && j < C; j++) {
            if (i & (1 << j)) {
                kei[j] = -kei[j];
                me++;
            }
        }
    }
    return me;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int R, int C, const int *uR, int *kei)
{
    if (C <= 0) {
        return 0;
    }

    const int limit = (R < C) ? R : C;
    const uintptr_t src_addr = (uintptr_t)uR;
    const uintptr_t dst_addr = (uintptr_t)kei;
    const size_t bytes = (size_t)C * (size_t)sizeof(int);
    const int disjoint = (bytes != 0) && (dst_addr + bytes <= src_addr || src_addr + bytes <= dst_addr);

    if (!disjoint) {
        int me = 0;
        int total = 1 << R;

        for (int i = 0; i < total; i++) {
            me = 0;
            for (int j = 0; j < C; j++) {
                kei[j] = uR[j];
            }
            for (int j = 0; j < R && j < C; j++) {
                if (i & (1 << j)) {
                    kei[j] = -kei[j];
                    me++;
                }
            }
        }

        return me;
    }

    int j = 0;
    while (j < C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(uR + j), vl);
        __riscv_vse32_v_i32m1((int32_t *)(kei + j), v, vl);
        j += (int)vl;
    }

    j = 0;
    while (j < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(kei + j), vl);
        v = __riscv_vneg_v_i32m1(v, vl);
        __riscv_vse32_v_i32m1((int32_t *)(kei + j), v, vl);
        j += (int)vl;
    }

    return limit;
}

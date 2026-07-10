/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3174
 * Dataset record id: teacher::codenet_78752baa867dee8c_simple_seed::grounded_direct_v1
 * sample_id: codenet_78752baa867dee8c_simple_seed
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
int find_change(char *a, const char p[][2], int n) {
    for (int i = 0; i < n; i++) {
        if (p[i][0] == *a) {
            *a = p[i][1];
            return 0;
        }
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_change(char *a, const char p[][2], int n)
{
    if (n <= 0) {
        return 1;
    }

    const uint8_t target = (uint8_t)*a;
    const uint8_t *base = (const uint8_t *)(const void *)p;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t keys = __riscv_vlse8_v_u8m1(base + (size_t)i * 2u, (ptrdiff_t)2, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(keys, target, vl);
        long idx = __riscv_vfirst_m_b8(m, vl);
        if (idx >= 0) {
            int hit = i + (int)idx;
            *a = p[hit][1];
            return 0;
        }
        i += (int)vl;
    }

    return 1;
}

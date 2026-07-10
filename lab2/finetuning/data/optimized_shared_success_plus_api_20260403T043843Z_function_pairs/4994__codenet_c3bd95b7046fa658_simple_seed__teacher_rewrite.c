/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4994
 * Dataset record id: teacher::codenet_c3bd95b7046fa658_simple_seed::grounded_direct_v1
 * sample_id: codenet_c3bd95b7046fa658_simple_seed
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
int apply_move_and_mark(int a, int *nx, int *ny, int n, int *restrict x, int *restrict y) {
    int cnt = 0;
    int cx = *nx;
    int cy = *ny;
    int found = 0;

    if (a == 1) cx += 1;
    if (a == 2) cy -= 1;
    if (a == 3) cx -= 1;

    for (int j = 0; j < n; ++j) {
        int match = (!found) && (x[j] == cx) && (y[j] == cy);
        cnt += match;
        x[j] = match ? -1 : x[j];
        y[j] = match ? -1 : y[j];
        found |= match;
    }

    *nx = cx;
    *ny = cy;
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_move_and_mark(int a, int *nx, int *ny, int n, int *restrict x, int *restrict y)
{
    int cnt = 0;
    int cx = *nx;
    int cy = *ny;

    if (a == 1) cx += 1;
    if (a == 2) cy -= 1;
    if (a == 3) cx -= 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(y + i), vl);

        vbool32_t mx = __riscv_vmseq_vx_i32m1_b32(vx, cx, vl);
        vbool32_t my = __riscv_vmseq_vx_i32m1_b32(vy, cy, vl);
        vbool32_t mm = __riscv_vmand_mm_b32(mx, my, vl);
        long first = __riscv_vfirst_m_b32(mm, vl);
        if (first >= 0) {
            int j = i + (int)first;
            x[j] = -1;
            y[j] = -1;
            cnt = 1;
            break;
        }

        i += (int)vl;
    }

    *nx = cx;
    *ny = cy;
    return cnt;
}

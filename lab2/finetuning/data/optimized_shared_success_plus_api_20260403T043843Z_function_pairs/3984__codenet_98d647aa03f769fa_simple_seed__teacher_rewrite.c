/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3984
 * Dataset record id: teacher::codenet_98d647aa03f769fa_simple_seed::grounded_direct_v1
 * sample_id: codenet_98d647aa03f769fa_simple_seed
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
int distance(const int *blocked, int n, int start, int goal, int *visited) {
    int i;
    int step;
    int dist = 0;

    if (n <= 0 || start < 0 || start >= n || goal < 0 || goal >= n) {
        return -1;
    }

    for (i = 0; i < n; ++i) {
        visited[i] = 0;
    }

    step = (goal >= start) ? 1 : -1;
    for (i = start; i != goal; i += step) {
        if (blocked[i] != 0) {
            return -1;
        }
        visited[i] = 1;
        dist++;
    }

    if (blocked[goal] != 0) {
        return -1;
    }

    visited[goal] = 1;
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int distance(const int *blocked, int n, int start, int goal, int *visited)
{
    if (n <= 0 || start < 0 || start >= n || goal < 0 || goal >= n) {
        return -1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)visited + i, vzero, vl);
        i += (int)vl;
    }

    int step = (goal >= start) ? 1 : -1;
    int dist = (goal >= start) ? (goal - start) : (start - goal);
    int remaining = dist;

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
    const int32_t *bptr = (const int32_t *)blocked + start;
    int32_t *vptr = (int32_t *)visited + start;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vblk = __riscv_vlse32_v_i32m1(bptr, byte_stride, vl);

        vbool32_t is_blocked = __riscv_vmsne_vx_i32m1_b32(vblk, 0, vl);
        long first = __riscv_vfirst_m_b32(is_blocked, vl);
        if (first >= 0) {
            if (first > 0) {
                size_t vl2 = __riscv_vsetvl_e32m1((size_t)first);
                vint32m1_t vones2 = __riscv_vmv_v_x_i32m1(1, vl2);
                __riscv_vsse32_v_i32m1(vptr, byte_stride, vones2, vl2);
            }
            return -1;
        }

        vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vsse32_v_i32m1(vptr, byte_stride, vones, vl);

        bptr += (ptrdiff_t)step * (ptrdiff_t)vl;
        vptr += (ptrdiff_t)step * (ptrdiff_t)vl;
        remaining -= (int)vl;
    }

    if (blocked[goal] != 0) {
        return -1;
    }

    visited[goal] = 1;
    return dist;
}

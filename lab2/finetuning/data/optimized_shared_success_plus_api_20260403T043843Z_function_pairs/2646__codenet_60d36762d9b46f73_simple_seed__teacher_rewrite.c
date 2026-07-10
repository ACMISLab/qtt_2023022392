/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2646
 * Dataset record id: teacher::codenet_60d36762d9b46f73_simple_seed::grounded_direct_v1
 * sample_id: codenet_60d36762d9b46f73_simple_seed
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
int bfs(int n, const int *sx, const int *sy, int *queue) {
    for (int i = 0; i < n; ++i) {
        queue[4 * i] = sx[i];
        queue[4 * i + 1] = sy[i];
        queue[4 * i + 2] = 0;
        queue[4 * i + 3] = i + 1;
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int n, const int *sx, const int *sy, int *queue)
{
    if (n <= 0) {
        return n;
    }

    ptrdiff_t qstride = (ptrdiff_t)4 * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(sx + i), vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(sy + i), vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);

        int32_t *qbase = (int32_t *)(queue + 4 * i);
        __riscv_vsse32_v_i32m1(qbase + 0, qstride, vx, vl);
        __riscv_vsse32_v_i32m1(qbase + 1, qstride, vy, vl);
        __riscv_vsse32_v_i32m1(qbase + 2, qstride, vzero, vl);
        __riscv_vsse32_v_u32m1((uint32_t *)(qbase + 3), qstride, vidx, vl);

        i += (int)vl;
    }

    return n;
}

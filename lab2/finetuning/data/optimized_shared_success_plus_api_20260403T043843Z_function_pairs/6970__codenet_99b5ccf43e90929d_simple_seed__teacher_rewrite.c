/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6970
 * Dataset record id: teacher::codenet_99b5ccf43e90929d_simple_seed::grounded_direct_v1
 * sample_id: codenet_99b5ccf43e90929d_simple_seed
 * split: val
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
int init_vertical_queue(int *q, int qsize, int x, int y, int h) {
    while (qsize > 0) {
        --qsize;
    }
    q[2 * qsize] = x;
    q[2 * qsize + 1] = y;
    ++qsize;
    for (int i = 1; i <= h; ++i) {
        q[2 * qsize] = x;
        q[2 * qsize + 1] = y + i;
        ++qsize;
    }
    return qsize;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_vertical_queue(int *q, int qsize, int x, int y, int h)
{
    int base = qsize;
    if (base > 0) {
        base = 0;
    }

    int count = h + 1;
    if (count < 1) {
        count = 1;
    }

    int idx = 0;
    int32_t *q32 = (int32_t *)q;
    const ptrdiff_t stride_bytes = (ptrdiff_t)sizeof(int32_t) * 2;

    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));

        int32_t *even = q32 + 2 * (base + idx);
        int32_t *odd = even + 1;

        vint32m1_t vx = __riscv_vmv_v_x_i32m1(x, vl);
        __riscv_vsse32_v_i32m1(even, stride_bytes, vx, vl);

        vuint32m1_t vindex = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vy = __riscv_vadd_vx_u32m1(vindex, (uint32_t)(y + idx), vl);
        __riscv_vsse32_v_u32m1((uint32_t *)odd, stride_bytes, vy, vl);

        idx += (int)vl;
    }

    return base + count;
}

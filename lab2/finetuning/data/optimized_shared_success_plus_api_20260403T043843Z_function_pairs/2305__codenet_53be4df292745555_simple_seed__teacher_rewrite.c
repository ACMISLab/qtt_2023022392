/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2305
 * Dataset record id: teacher::codenet_53be4df292745555_simple_seed::grounded_direct_v1
 * sample_id: codenet_53be4df292745555_simple_seed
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
int find_lowest_nonzero(const int *restrict t, int cols, int current, int i)
{
    int lowest = current;
    while (current >= 0)
    {
        while ((lowest >= 0) && (t[lowest * cols + i] == 0))
        {
            --lowest;
        }
        if (lowest < 0)
        {
            current = -1;
        }
        else
        {
            current = -1;
        }
    }
    return lowest;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_lowest_nonzero(const int *restrict t, int cols, int current, int i)
{
    if (current < 0) {
        return current;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(current + 1));
    vuint32m1_t best_p1 = __riscv_vmv_v_x_u32m1(0, vlmax);

    int row = 0;
    while (row <= current) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(current - row + 1));
        const int *base = t + (ptrdiff_t)row * (ptrdiff_t)cols + i;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx_p1 = __riscv_vadd_vx_u32m1(vid, (uint32_t)row + 1u, vl);
        best_p1 = __riscv_vmaxu_vv_u32m1_m(m, best_p1, idx_p1, vl);

        row += (int)vl;
    }

    vuint32m1_t init = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t red = __riscv_vredmaxu_vs_u32m1_u32m1(best_p1, init, vlmax);
    uint32_t best_row_p1 = __riscv_vmv_x_s_u32m1_u32(red);
    return best_row_p1 ? (int)(best_row_p1 - 1u) : -1;
}

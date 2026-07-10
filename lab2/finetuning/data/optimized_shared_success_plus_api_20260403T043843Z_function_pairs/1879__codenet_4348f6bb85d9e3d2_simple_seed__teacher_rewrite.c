/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1879
 * Dataset record id: teacher::codenet_4348f6bb85d9e3d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_4348f6bb85d9e3d2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int init_dist_and_find_goal(const char *maze, int *d, int height, int width, int num, int inf) {
    int total = height * width;
    int goal = -1;
    for (int i = 0; i < total; ++i) {
        d[i] = inf;
        if (maze[i] == (char)(num + '0')) {
            goal = i;
        }
    }
    return goal;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_dist_and_find_goal(const char *maze, int *d, int height, int width, int num, int inf)
{
    int total = height * width;
    if (total <= 0) return -1;

    const char target = (char)(num + '0');

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v_inf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)(d + i), v_inf, vl);

        i += (int)vl;
    }

    int goal = -1;
    size_t remaining = (size_t)total;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);
        const int8_t *base = (const int8_t *)(maze + (remaining - 1));
        vint8m1_t v = __riscv_vlse8_v_i8m1(base, (ptrdiff_t)-1, vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)target, vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            goal = (int)(remaining - 1 - (size_t)first);
            break;
        }
        remaining -= vl;
    }

    return goal;
}

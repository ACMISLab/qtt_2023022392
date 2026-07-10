/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0809
 * Dataset record id: teacher::codenet_11b08f7d591e29da_simple_seed::grounded_direct_v1
 * sample_id: codenet_11b08f7d591e29da_simple_seed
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
int find_target_linear(const char *maze, int h, int w, int num) {
    int i = 0;
    int total = h * w;
    char target = (char)('1' + num);
    while (i < total) {
        if (maze[i] == target) {
            return i;
        }
        ++i;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_linear(const char *maze, int h, int w, int num)
{
    int total = h * w;
    char target = (char)('1' + num);

    if (total <= 0) {
        return -1;
    }

    const uint8_t *maze_u8 = (const uint8_t *)maze;
    size_t base = 0;
    size_t n = (size_t)total;
    while (base < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - base);
        vuint8m1_t v = __riscv_vle8_v_u8m1(maze_u8 + base, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)target, vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            return (int)(base + (size_t)first);
        }
        base += vl;
    }
    return -1;
}

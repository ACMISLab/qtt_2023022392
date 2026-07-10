/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6004
 * Dataset record id: teacher::codenet_252e434eb0dc38b4_simple_seed::whitelist_strict_v1
 * sample_id: codenet_252e434eb0dc38b4_simple_seed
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
int distance(char start, char goal, int h, int w, unsigned char *visited) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        visited[i] = 0;
    }
    return (start == goal) ? 0 : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int distance(char start, char goal, int h, int w, unsigned char *visited)
{
    int n = h * w;

    if (n > 0) {
        uint8_t *p = (uint8_t *)visited;
        size_t avl = (size_t)n;
        while (avl) {
            size_t vl = __riscv_vsetvl_e8m8(avl);
            __riscv_vse8_v_u8m8(p, __riscv_vmv_v_x_u8m8(0, vl), vl);
            p += vl;
            avl -= vl;
        }
    }

    return (start == goal) ? 0 : -1;
}

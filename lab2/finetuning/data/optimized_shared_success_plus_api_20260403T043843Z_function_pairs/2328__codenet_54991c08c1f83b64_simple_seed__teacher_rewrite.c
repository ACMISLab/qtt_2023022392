/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2328
 * Dataset record id: teacher::codenet_54991c08c1f83b64_simple_seed::grounded_direct_v1
 * sample_id: codenet_54991c08c1f83b64_simple_seed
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
int simple_path_steps(const char *grid, int rows, int cols, int start, int goal) {
    int n = rows * cols;
    int cur = start;
    int steps = 0;
    if (rows <= 0 || cols <= 0 || start < 0 || goal < 0 || start >= n || goal >= n) return -1;
    if (grid[start] == 'X' || grid[goal] == 'X') return -1;
    while (cur != goal && steps < n) {
        int cr = cur / cols;
        int cc = cur - cr * cols;
        int gr = goal / cols;
        int gc = goal - gr * cols;
        int dr = (gr > cr) - (gr < cr);
        int dc = (gc > cc) - (gc < cc);
        int next = cur + dr * cols + (dr == 0) * dc;
        if (next < 0 || next >= n || grid[next] == 'X') return -1;
        cur = next;
        steps++;
    }
    return cur == goal ? steps : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_steps(const char *grid, int rows, int cols, int start, int goal)
{
    int n = rows * cols;
    int cur = start;
    int steps = 0;

    if (rows <= 0 || cols <= 0 || start < 0 || goal < 0 || start >= n || goal >= n) return -1;
    if (grid[start] == 'X' || grid[goal] == 'X') return -1;
    if (start == goal) return 0;

    int cr0 = start / cols;
    int gr = goal / cols;
    int cc0 = start - cr0 * cols;
    int gc = goal - gr * cols;

    int dr = (gr > cr0) - (gr < cr0);
    int dc = (gc > cc0) - (gc < cc0);

    int vert_steps = gr - cr0;
    if (vert_steps < 0) vert_steps = -vert_steps;
    int horiz_steps = gc - cc0;
    if (horiz_steps < 0) horiz_steps = -horiz_steps;

    if (vert_steps) {
        long stride = (long)dr * (long)cols;
        const int8_t *map_ptr = (const int8_t *)(grid + start + (ptrdiff_t)stride);
        int done = 0;
        while (done < vert_steps) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(vert_steps - done));
            const int8_t *p = map_ptr + (ptrdiff_t)done * (ptrdiff_t)stride;
            vint8m1_t vmap = __riscv_vlse8_v_i8m1(p, stride, vl);
            vbool8_t mobs = __riscv_vmseq_vx_i8m1_b8(vmap, (int8_t)'X', vl);
            if (__riscv_vcpop_m_b8(mobs, vl) != 0) {
                return -1;
            }
            done += (int)vl;
        }
        cur = start + vert_steps * (dr * cols);
        steps += vert_steps;
    }

    if (horiz_steps) {
        long stride = (long)dc;
        const int8_t *map_ptr = (const int8_t *)(grid + cur + (ptrdiff_t)stride);
        int done = 0;
        while (done < horiz_steps) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(horiz_steps - done));
            const int8_t *p = map_ptr + (ptrdiff_t)done * (ptrdiff_t)stride;
            vint8m1_t vmap = __riscv_vlse8_v_i8m1(p, stride, vl);
            vbool8_t mobs = __riscv_vmseq_vx_i8m1_b8(vmap, (int8_t)'X', vl);
            if (__riscv_vcpop_m_b8(mobs, vl) != 0) {
                return -1;
            }
            done += (int)vl;
        }
        cur = cur + horiz_steps * dc;
        steps += horiz_steps;
    }

    return (cur == goal) ? steps : -1;
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0916
 * Dataset record id: teacher::codenet_1b749f05fbe52a00_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b749f05fbe52a00_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_target_distance(const char *maze, const int *d, int n, int m, char e) {
    int total = n * m;
    for (int i = 0; i < total; ++i) {
        if (maze[i] == e) {
            return d[i];
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_distance(const char *maze, const int *d, int n, int m, char e)
{
    int total = n * m;
    unsigned char target = (unsigned char)e;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(total - i));
        vuint8m8_t vmaze = __riscv_vle8_v_u8m8((const unsigned char *)(maze + i), vl);
        vbool1_t m_eq = __riscv_vmseq_vx_u8m8_b1(vmaze, target, vl);
        long pos = __riscv_vfirst_m_b1(m_eq, vl);
        if (pos >= 0) {
            return d[i + (int)pos];
        }
        i += (int)vl;
    }
    return -1;
}

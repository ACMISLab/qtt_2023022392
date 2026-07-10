/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3103
 * Dataset record id: teacher::codenet_75068da79c2dd60c_simple_seed::grounded_direct_v1
 * sample_id: codenet_75068da79c2dd60c_simple_seed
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
int simple_path_scan(const char *map, int *d, int n, int s, int g) {
    int i;
    if (s < 0 || g < 0 || s >= n || g >= n || s > g) return -1;
    if (map[s] == 'X' || map[g] == 'X') return -1;
    d[s] = 0;
    i = s;
    while (i < g) {
        if (map[i + 1] == 'X') return -1;
        d[i + 1] = d[i] + 1;
        ++i;
    }
    return d[g];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_scan(const char *map, int *d, int n, int s, int g)
{
    if (s < 0 || g < 0 || s >= n || g >= n || s > g) return -1;
    if (map[s] == 'X' || map[g] == 'X') return -1;

    d[s] = 0;
    if (s == g) return d[g];

    int pos = s + 1;
    int base = 1;

    while (pos <= g) {
        int remain = g - pos + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remain);

        vint8m1_t vmap = __riscv_vle8_v_i8m1((const int8_t *)(map + pos), vl);
        vbool8_t mx = __riscv_vmseq_vx_i8m1_b8(vmap, (int8_t)'X', vl);
        if (__riscv_vcpop_m_b8(mx, vl) != 0) {
            int j = 0;
            for (; j < (int)vl; ++j) {
                if (map[pos + j] == 'X') break;
                d[pos + j] = base + j;
            }
            return -1;
        }

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vout = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(d + pos), vout, vl);

        pos += (int)vl;
        base += (int)vl;
    }

    return d[g];
}

/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5605
 * Dataset record id: teacher::codenet_e200e69cf99a66fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_e200e69cf99a66fd_simple_seed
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
int simple_grid_distance(const char *c, int *d, int n, int start, int goal) {
    int i = start;
    int dist = 0;
    while (i < n && i <= goal && c[i] != 'X') {
        d[i] = dist;
        ++i;
        ++dist;
    }
    return (i > goal) ? (dist - 1) : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_grid_distance(const char *c, int *d, int n, int start, int goal)
{
    if (start >= n || start > goal) {
        return -1;
    }

    int limit = n;
    long long goal1 = (long long)goal + 1;
    if (goal1 < (long long)limit) {
        limit = (int)goal1;
    }

    const uint8_t *p = (const uint8_t *)c + (size_t)start;
    size_t rem = (size_t)(limit - start);

    size_t off = 0;
    int len = 0;
    while (off < rem) {
        size_t vl = __riscv_vsetvl_e8m1(rem - off);
        vuint8m1_t vc = __riscv_vle8_v_u8m1(p + off, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'X', vl);
        long idx = __riscv_vfirst_m_b8(m, vl);
        if (idx >= 0) {
            len = (int)off + (int)idx;
            break;
        }
        off += vl;
    }
    if (off >= rem) {
        len = (int)rem;
    }

    int pos = 0;
    while (pos < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - pos));
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vout = __riscv_vadd_vx_u32m1(vidx, (uint32_t)pos, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(d + start + pos), vout, vl);
        pos += (int)vl;
    }

    int stop = start + len;
    return (stop > goal) ? (len - 1) : -1;
}

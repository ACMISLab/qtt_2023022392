/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7096
 * Dataset record id: teacher::codenet_cbd2043c90c6102f_simple_seed::grounded_direct_v1
 * sample_id: codenet_cbd2043c90c6102f_simple_seed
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
int bfs_count(const int *R, int num, int src, int *D, int *queue) {
    int head = 0;
    int tail = 0;
    int count = 0;

    if (num <= 0 || src < 0 || src >= num) {
        return 0;
    }

    for (int i = 0; i < num; ++i) {
        D[i] = 100;
    }

    D[src] = 0;
    queue[tail++] = src;

    while (head < tail) {
        int cur = queue[head++];
        for (int dst = 0; dst < num; ++dst) {
            if (R[cur * num + dst] == 1 && D[dst] == 100) {
                D[dst] = D[cur] + 1;
                queue[tail++] = dst;
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_count(const int *R, int num, int src, int *D, int *queue)
{
    int head = 0;
    int tail = 0;
    int count = 0;

    if (num <= 0 || src < 0 || src >= num) {
        return 0;
    }

    for (int i = 0; i < num; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(num - i));
        vint32m1_t v100 = __riscv_vmv_v_x_i32m1(100, vl);
        __riscv_vse32_v_i32m1((int32_t *)(D + i), v100, vl);
        i += (int)vl;
    }

    D[src] = 0;
    queue[tail++] = src;

    while (head < tail) {
        int cur = queue[head++];
        int nextd = D[cur] + 1;
        const int *row = R + cur * num;

        for (int dst = 0; dst < num; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(num - dst));

            vint32m1_t vR = __riscv_vle32_v_i32m1((const int32_t *)(row + dst), vl);
            vint32m1_t vD = __riscv_vle32_v_i32m1((const int32_t *)(D + dst), vl);

            vbool32_t mR = __riscv_vmseq_vx_i32m1_b32(vR, 1, vl);
            vbool32_t mD = __riscv_vmseq_vx_i32m1_b32(vD, 100, vl);
            vbool32_t m = __riscv_vmand_mm_b32(mR, mD, vl);

            size_t found = __riscv_vcpop_m_b32(m, vl);
            if (found != 0) {
                vint32m1_t vnextd = __riscv_vmv_v_x_i32m1(nextd, vl);
                __riscv_vse32_v_i32m1_m(m, (int32_t *)(D + dst), vnextd, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vdst = __riscv_vadd_vx_u32m1(vid, (uint32_t)dst, vl);
                vuint32m1_t vpacked = __riscv_vcompress_vm_u32m1(vdst, m, vl);

                size_t vlq = __riscv_vsetvl_e32m1(found);
                __riscv_vse32_v_u32m1((uint32_t *)(queue + tail), vpacked, vlq);
                tail += (int)found;
                count += (int)found;
            }

            dst += (int)vl;
        }
    }

    return count;
}

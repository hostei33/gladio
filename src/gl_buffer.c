#define _GNU_SOURCE
#include <sys/mman.h>

#include "gladio.h"
#include "gl_context.h"

extern void getRangeIndices(const void* indices, GLsizei count, GLenum indexType, GLint basevertex, GLuint* range);

GLBuffer* GLBuffer_getBound(GLenum target) {
    GLClientState* clientState = currentGLContext->clientState;
    return clientState->vao->buffer[indexOfGLTarget(target)];
}

void GLBuffer_setBound(GLenum target, GLuint id) {
    GLClientState* clientState = currentGLContext->clientState;
    
    GLBuffer* buffer = NULL;
    if (id > 0) {
        buffer = SparseArray_get(clientState->buffers, id);
        if (!buffer) {
            buffer = calloc(1, sizeof(GLBuffer));
            buffer->id = id;
            SparseArray_put(clientState->buffers, id, buffer);
        }
        buffer->type = target;
    }
    
    clientState->vao->buffer[indexOfGLTarget(target)] = buffer;
}

GLenum GLBuffer_getType(GLuint id) {
    GLBuffer* buffer = SparseArray_get(currentGLContext->clientState->buffers, id);
    return buffer ? buffer->type : GL_NONE;
}

static void unmapBuffer(GLBuffer* buffer) {
    if (buffer->mappedData) {
        munmap(buffer->mappedData, buffer->size);
        buffer->mappedData = NULL;
        buffer->size = 0;
    }
}

bool GLBuffer_mapMemory(GLBuffer* buffer, int fd, int size) {
    unmapBuffer(buffer);
    
    void* mappedData = mmap(NULL, size, PROT_WRITE | PROT_READ, MAP_SHARED, fd, 0);
    if (mappedData == MAP_FAILED) return false;
    memset(mappedData, 0, size);

    CLOSEFD(fd);
    buffer->mappedData = mappedData;
    buffer->size = size;
    return true;
}

void GLBuffer_delete(GLuint id) {
    GLClientState* clientState = currentGLContext->clientState;
    GLBuffer* buffer = SparseArray_get(clientState->buffers, id);
    if (buffer) {
        for (int i = 0; i < clientState->vertexArrays.size; i++) {
            GLVertexArrayObject* vbo = clientState->vertexArrays.entries[i].value;
            for (int j = 0; j < MAX_BUFFER_TARGETS; j++) if (vbo->buffer[j] == buffer) vbo->buffer[j] = NULL;
        }
        for (int i = 0; i < MAX_BUFFER_TARGETS; i++) {
            if (clientState->defaultVAO.buffer[i] == buffer) clientState->defaultVAO.buffer[i] = NULL;
        }        

        ArraySet_remove(&clientState->persistentBuffers, buffer);
        unmapBuffer(buffer);
        MEMFREE(buffer);
        SparseArray_remove(clientState->buffers, id);
    }
}

void GLBuffer_onDestroy(GLClientState* clientState) {
    for (int i = clientState->buffers->size-1; i >= 0; i--) {
        GLBuffer* buffer = clientState->buffers->entries[i].value;
        unmapBuffer(buffer);
        MEMFREE(buffer);
        SparseArray_removeAt(clientState->buffers, i);
    }
}

void GLBuffer_getParamsv(GLenum target, GLenum pname, GLint* params) {
    GLBuffer* buffer = GLBuffer_getBound(target);
    if (!buffer) {
        *params = 0;
        return;
    }
    
    switch (pname) {
        case GL_BUFFER_ACCESS:
        case GL_BUFFER_ACCESS_FLAGS:
            *params = buffer->access;
            break;
        case GL_BUFFER_IMMUTABLE_STORAGE:
        case GL_BUFFER_STORAGE_FLAGS:
            *params = 0;
            break;
        case GL_BUFFER_MAPPED:
            *params = buffer->mapped ? GL_TRUE : GL_FALSE;
            break;
        case GL_BUFFER_MAP_LENGTH:
            *params = buffer->mapLength;
            break; 
        case GL_BUFFER_MAP_OFFSET:
            *params = buffer->mapOffset;
            break;
        case GL_BUFFER_SIZE:
            *params = buffer->size;
            break;
        case GL_BUFFER_USAGE:
            *params = buffer->usage;
            break;            
    }
}

GLuint GLBuffer_getBindingId(GLenum target) {
    GLClientState* clientState = currentGLContext->clientState;
    GLBuffer* buffer = clientState->vao->buffer[indexOfGLTarget(target)];
    return buffer ? buffer->id : 0;
}

void flushMappedPersistentBuffers(GLsizei drawCount, const void* indices, GLenum indexType, GLint basevertex) {
    if (currentGLContext->clientState->persistentBuffers.size == 0) return;

    int drawStart = basevertex;
    int drawEnd = drawStart + drawCount - 1;
    if (indexType != GL_NONE) {
        GLBuffer* elementArrayBuffer = GLBuffer_getBound(GL_ELEMENT_ARRAY_BUFFER);
        if (elementArrayBuffer) {
            if (elementArrayBuffer->persistent) {
                int length = drawCount * sizeofGLType(indexType);
                glFlushMappedBufferRange(GL_ELEMENT_ARRAY_BUFFER, (uint64_t)indices, length);
            }

            indices = elementArrayBuffer->mappedData + (uint64_t)indices;
        }

        GLuint range[2];
        getDrawIndicesRange(indices, drawCount, indexType, basevertex, range);
        drawStart = range[0];
        drawEnd = range[1];
    }

    GLuint oldBufferId = GLBuffer_getBindingId(GL_ARRAY_BUFFER);
    GLClientState* clientState = currentGLContext->clientState;
    for (int i = 0, j; i < clientState->persistentBuffers.size; i++) {
        GLBuffer* buffer = clientState->persistentBuffers.values[i];
        GLintptr flushStart = INT32_MAX;
        GLintptr flushEnd = 0;

        if (buffer->id != oldBufferId) glBindBuffer(GL_ARRAY_BUFFER, buffer->id);
        for (j = 0; j < clientState->vao->maxEnabledAttribs; j++) {
            if (!clientState->vao->attribs[j].enabled) continue;
            GLVertexAttrib* vertexAttrib = &clientState->vao->attribs[j];
            if (vertexAttrib->boundBuffer == buffer) {
                GLintptr bufStart = drawStart * vertexAttrib->stride + vertexAttrib->baseOffset;
                GLintptr bufEnd = drawEnd * vertexAttrib->stride + vertexAttrib->baseOffset + vertexAttrib->stride;
                flushStart = MIN(flushStart, bufStart);
                flushEnd = MAX(flushEnd, bufEnd);
            }
        }
        if (flushEnd > 0) glFlushMappedBufferRange(GL_ARRAY_BUFFER, flushStart, flushEnd - flushStart);
        if (buffer->id != oldBufferId) glBindBuffer(GL_ARRAY_BUFFER, oldBufferId);
    }
}
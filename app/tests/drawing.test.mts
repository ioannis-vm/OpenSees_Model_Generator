import assert from 'node:assert/strict'
import { drawCandidates, snapPlanePoint, pointAtLength, planeToScreen, screenToPlane } from '../src/drawing.ts'
import type { DrawSettings } from '../src/drawing.ts'
const settings: DrawSettings = { mode: 'beam', gridSpacing: 1, snapGrid: true, snapEnds: true, snapMid: true, ortho: false }
const model = { nodes: [{name:'A',coordinates:[0,0]},{name:'B',coordinates:[4,0]},{name:'C',coordinates:[4,3]}], elements:[{name:'Beam',nodes:['A','B']}] }
const candidates=drawCandidates(model,settings)
assert.deepEqual(snapPlanePoint([2.02,0.02],candidates,settings,100).point,{coordinates:[2,0],midpointElement:'Beam'})
assert.deepEqual(snapPlanePoint([3.99,3.01],candidates,settings,100).point,{coordinates:[4,3],node:'C'})
assert.deepEqual(snapPlanePoint([1.49,2.6],candidates,settings,100).point,{coordinates:[1,3]})
const start={coordinates:[0.25,0.25]}
const ortho={...settings,ortho:true}
assert.deepEqual(snapPlanePoint([3.1,1.1],candidates,ortho,100,start).point,{coordinates:[3,0.25]})
assert.deepEqual(pointAtLength(start,[8,1],2.25,ortho,candidates)?.point,{coordinates:[2.5,0.25]})
assert.deepEqual(pointAtLength({coordinates:[0,0]},[2.1,0],2,settings,candidates)?.point,{coordinates:[2,0],midpointElement:'Beam'})
assert.equal(pointAtLength(start,start.coordinates,2.25,ortho,candidates),null)
assert.equal(pointAtLength(start,[8,1],-2.25,ortho,candidates),null)
const transform={originX:320,originY:200,pixelsPerUnit:20}
const screen=planeToScreen([1.25,-2.5],transform)
assert.deepEqual(screenToPlane(screen.x,screen.y,transform),[1.25,-2.5])
console.log('CAD plane transform, snap identity, ortho & exact length tests passed')

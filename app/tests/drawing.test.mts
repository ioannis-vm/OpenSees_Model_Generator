import assert from 'node:assert/strict'
import { drawCandidates, snapPlanePoint, pointAtLength, planeToScreen, screenToPlane, planeToWorld, worldToPlane, resolveWorkPlane, isOnWorkPlane, planarDistance } from '../src/drawing.ts'
import type { DrawSettings } from '../src/drawing.ts'
const settings: DrawSettings = { mode: 'beam', gridSpacing: 1, snapGrid: true, snapEnds: true, snapMid: true, ortho: false }
const model = { nodes: [{name:'A',coordinates:[0,0]},{name:'B',coordinates:[4,0]},{name:'C',coordinates:[4,3]}], elements:[{name:'Beam',nodes:['A','B']}] }
const candidates=drawCandidates(model,settings)
assert.deepEqual(snapPlanePoint([2.02,0.02],candidates,settings,100)?.point,{coordinates:[2,0],midpointElement:'Beam'})
assert.deepEqual(snapPlanePoint([3.99,3.01],candidates,settings,100)?.point,{coordinates:[4,3],node:'C'})
assert.deepEqual(snapPlanePoint([1.49,2.6],candidates,settings,100)?.point,{coordinates:[1,3]})
const start={coordinates:[0.25,0.25]}
const ortho={...settings,ortho:true}
assert.deepEqual(snapPlanePoint([3.1,1.1],candidates,ortho,100,start)?.point,{coordinates:[3,0.25]})
assert.deepEqual(pointAtLength(start,[8,1],2.25,ortho,candidates)?.point,{coordinates:[2.5,0.25]})
assert.deepEqual(pointAtLength({coordinates:[0,0]},[2.1,0],2,settings,candidates)?.point,{coordinates:[2,0],midpointElement:'Beam'})
assert.equal(pointAtLength(start,start.coordinates,2.25,ortho,candidates),null)
assert.equal(pointAtLength(start,[8,1],-2.25,ortho,candidates),null)
const transform={originX:320,originY:200,pixelsPerUnit:20}
const screen=planeToScreen([1.25,-2.5],transform)
assert.deepEqual(screenToPlane(screen.x,screen.y,transform),[1.25,-2.5])
console.log('CAD plane transform, snap identity, ortho & exact length tests passed')

const spatial = {
  nodes: [
    {name:'A',coordinates:[0,0,5]}, {name:'B',coordinates:[4,0,5]},
    {name:'off',coordinates:[2,0,8]}, {name:'below',coordinates:[3,2,4]},
    {name:'above',coordinates:[3,2,6]}, {name:'Y1',coordinates:[7,1,1]},
    {name:'Y2',coordinates:[7,5,1]}, {name:'Z1',coordinates:[1,9,1]},
    {name:'Z2',coordinates:[3,9,5]},
  ],
  elements:[
    {name:'top',nodes:['A','B']},
    {name:'crossing',nodes:['below','above']},
    {name:'side',nodes:['Y1','Y2']},
    {name:'front',nodes:['Z1','Z2']},
  ],
}
const xy:DrawSettings={...settings,dimension:3,plane:'XY',offset:5}
const xyPlane=resolveWorkPlane(xy)!
assert.deepEqual(planeToWorld([1,2],xyPlane),[1,2,5])
assert.deepEqual(worldToPlane([1,2,8],xyPlane),[1,2])
assert.equal(isOnWorkPlane([1,2,8],xyPlane),false)
assert.equal(isOnWorkPlane([1,2,5],xyPlane),true)
const xyCandidates=drawCandidates(spatial,xy)
assert.equal(xyCandidates.some(c=>c.point.node==='off'),false)
assert.deepEqual(snapPlanePoint([2,0],xyCandidates,xy,100)?.point,{coordinates:[2,0,5],midpointElement:'top'})
assert.deepEqual(snapPlanePoint([3,2],xyCandidates,xy,100)?.point,{coordinates:[3,2,5],midpointElement:'crossing'})
assert.deepEqual(snapPlanePoint([2.1,1.1],xyCandidates,xy,100)?.point,{coordinates:[2,1,5]})
const yz:DrawSettings={...settings,dimension:3,plane:'YZ',offset:7,ortho:true}
const yzPlane=resolveWorkPlane(yz)!
assert.deepEqual(planeToWorld([2,3],yzPlane),[7,2,3])
assert.deepEqual(worldToPlane([7,2,3],yzPlane),[2,3])
const yzCandidates=drawCandidates(spatial,yz)
assert.deepEqual(snapPlanePoint([3.01,1.02],yzCandidates,yz,100)?.point,{coordinates:[7,3,1],midpointElement:'side'})
const from={coordinates:[7,1,1],node:'Y1'}
assert.deepEqual(pointAtLength(from,[2,4],2.5,yz,yzCandidates)?.point,{coordinates:[7,1,3.5]})
assert.equal(planarDistance(from.coordinates,[7,1,3.5]),2.5)
const xz:DrawSettings={...settings,dimension:3,plane:'XZ',offset:9}
const xzPlane=resolveWorkPlane(xz)!
assert.deepEqual(planeToWorld([-4,7],xzPlane),[-4,9,7])
const xzCandidates=drawCandidates(spatial,xz)
assert.deepEqual(snapPlanePoint([2.02,3.01],xzCandidates,xz,100)?.point,{coordinates:[2,9,3],midpointElement:'front'})
assert.deepEqual(snapPlanePoint([4.49,-2.6],xzCandidates,xz,100)?.point,{coordinates:[4,9,-3]})
assert.equal(pointAtLength(from,[4,5],2,xz,xzCandidates),null)
assert.equal(snapPlanePoint([1,2],[],{...xz,offset:NaN},100),null)
assert.equal(snapPlanePoint([1,2],[],xz,0),null)
// A projected midpoint 3 units above the plane cannot attract a cursor.
const ghostModel={nodes:[{name:'up1',coordinates:[0,0,8]},{name:'up2',coordinates:[4,0,8]}],elements:[{name:'ghost',nodes:['up1','up2']}]}
assert.deepEqual(drawCandidates(ghostModel,xy),[])
assert.deepEqual(snapPlanePoint([2,0],drawCandidates(ghostModel,xy),xy,100)?.point,{coordinates:[2,0,5]})
// Stale candidates from another work plane are ignored defensively.
assert.deepEqual(snapPlanePoint([3,1],yzCandidates,xy,100)?.point,{coordinates:[3,1,5]})
console.log('3D XY/XZ/YZ offsets, true world snap identity, no projected false connectivity, exact typed length passed')

const named: DrawSettings = {...settings, referenceGrids:[
  {axis:'X',lines:[{name:'A',coordinate:0.4},{name:'B',coordinate:3.7}]},
  {axis:'Z',lines:[{name:'Base',coordinate:0},{name:'Roof',coordinate:5.2}]}
]}
assert.deepEqual(snapPlanePoint([3.3,4.9],[],named,100)?.point.coordinates,[3.7,5.2])
assert.deepEqual(snapPlanePoint([3.3,4.9],[],{...named,referenceGrids:named.referenceGrids!.slice(0,1)},100)?.point.coordinates,[3.7,5])
assert.deepEqual(snapPlanePoint([3.3,4.9],[],{...named,ortho:true},100,{coordinates:[0.4,4.8]})?.point.coordinates,[3.7,4.8])
assert.deepEqual(snapPlanePoint([3.3,4.9],[],{...named,snapGrid:false},100)?.point.coordinates,[3.3,4.9])

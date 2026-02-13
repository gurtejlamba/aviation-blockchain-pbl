'use strict';

const { Contract } = require('fabric-contract-api');

class AviationContract extends Contract {

  async registerPart(ctx, partID, manufacturer) {
    const exists = await ctx.stub.getState(partID);
    if (exists && exists.length > 0) {
      throw new Error('Part already exists');
    }

    const part = {
      partID: partID,
      manufacturer: manufacturer,
      maintenance: []
    };

    await ctx.stub.putState(partID, Buffer.from(JSON.stringify(part)));
    return 'Part registered successfully';
  }

  async logMaintenance(ctx, partID, eventType, description) {
    const data = await ctx.stub.getState(partID);
    if (!data || data.length === 0) {
      throw new Error('Part does not exist');
    }

    const part = JSON.parse(data.toString());

    part.maintenance.push({
      eventType: eventType,
      description: description,
      timestamp: new Date().toISOString()
    });

    await ctx.stub.putState(partID, Buffer.from(JSON.stringify(part)));
    return 'Maintenance logged successfully';
  }

  async getPartHistory(ctx, partID) {
    const data = await ctx.stub.getState(partID);
    if (!data || data.length === 0) {
      throw new Error('Part does not exist');
    }
    return data.toString();
  }
}

module.exports = AviationContract;

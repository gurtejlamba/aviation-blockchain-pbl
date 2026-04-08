FROM node:lts

ARG CC_SERVER_PORT=9999
WORKDIR /usr/src/app

COPY --chown=node:node . /usr/src/app
RUN npm install --omit=dev

EXPOSE $CC_SERVER_PORT
ENV NODE_ENV=production

USER node
CMD node_modules/.bin/fabric-chaincode-node server --chaincode-address=$CHAINCODE_SERVER_ADDRESS --chaincode-id=$CHAINCODE_ID
